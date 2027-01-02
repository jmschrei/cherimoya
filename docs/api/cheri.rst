cherimoya.cheri
===============

.. module:: cherimoya.cheri

The Cheri Block, Cherimoya's adaptation of the ConvNeXt block, and the
convolution and normalization inside it. :doc:`../architecture` explains the
block and when each of its implementations runs.


CheriBlock
----------

.. autoclass:: CheriBlock
   :members: forward
   :undoc-members:
   :show-inheritance:

   .. rubric:: Constructor

   .. automethod:: __init__


fused_dilated_conv_norm
-----------------------

.. autofunction:: fused_dilated_conv_norm

It runs the Triton kernel for an input on a GPU, with or without gradients, and
PyTorch operations for any other. The two agree up to rounding.


FusedDilatedConvNorm
--------------------

.. autoclass:: FusedDilatedConvNorm
   :members: forward
   :undoc-members:
   :show-inheritance:

   .. rubric:: Constructor

   .. automethod:: __init__

The module that each :class:`CheriBlock` holds as ``block.conv``. It owns the
depthwise weight, ``block.conv.conv_weight``, and calls
:func:`fused_dilated_conv_norm`. ``block.conv_weight`` is a read-only alias.

It gives attribution methods that find their targets in ``named_modules``, such
as DeepLIFT/SHAP, a module to hook and a type to register a rule for. See
:func:`cherimoya.deep_lift_shap.attribution_ops`.

.. note::

   Without gradients on a GPU, the inference megakernel runs instead of this
   module, so a hook on ``block.conv`` does not fire there. It does with
   gradients, and on the CPU.


FusedDilatedConvNormFunc
------------------------

.. autoclass:: FusedDilatedConvNormFunc
   :members: forward, backward
   :undoc-members:

The ``torch.autograd.Function`` that :func:`fused_dilated_conv_norm` calls on a
GPU, which has two sets of Triton kernels:

* The fixed kernels run when ``x`` is float32, bfloat16 or float16, ``w`` is
  float32, the number of filters is a multiple of 8 from 40 to 256 and
  ``C * L`` is a multiple of 16. They take their settings from a table, so every
  process computes the same bits.
* The autotuned kernels run for every other input, and for all of them under
  Triton 3.8. The first call for a shape times several settings and keeps the
  fastest. The setting decides the order in which the sums are added up, so
  processes that choose different ones differ in the last bits.

The backward pass computes the convolution again rather than keeping it, which
saves a tensor the size of the input. A second derivative raises an error. Move
the model and its input to the CPU for Hessians and gradient penalties.


Training function
-----------------

In training mode on a GPU, a block runs as one differentiable function when it
meets the conditions listed in :ref:`the forward paths <forward-paths>`. It keeps
the block's input and two sums per example for the backward pass, where the
modules would keep six tensors of the size of the input. A block with a hook on
any of its layers, or with one replaced, runs its modules, and so does a block in
evaluation mode, in which attributions run. The two add up the same terms in
another order and differ by rounding. Second derivatives raise an error here too.


Inference megakernel
--------------------

Without gradients on a GPU, a block runs as two kernels. These need its linear
weights in the precision of their products:

* ``.eval()`` converts the weights once and keeps the result, outside of what
  ``torch.compile`` compiles. Without ``.eval()`` the predictions are the same,
  but every call converts the weights again. :doc:`../benchmarks` has the cost.
* ``.train()`` drops the converted weights, and ``load_state_dict`` renews them.
  They are not in the state dict.
* A weight that is written in place in evaluation mode, by hand or by an
  :class:`~cherimoya.EMA` swap, makes the converted ones out of date.
  :class:`~cherimoya.Cherimoya` notices and renews them before each call. A block
  that is compiled and called on its own needs another ``.eval()``.
