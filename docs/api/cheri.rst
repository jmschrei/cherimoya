cherimoya.cheri
===============

.. module:: cherimoya.cheri

The Cheri Block — Cherimoya's adaptation of the ConvNeXt block — plus
the fused dilated-conv-plus-layer-norm dispatcher used inside it. For
the high-level model see :doc:`model`; for the architectural story
behind these primitives see :doc:`../architecture`.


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

Public dispatcher used inside :class:`CheriBlock`. Routes to the
training Triton kernel for a CUDA input when Triton is available,
whether or not gradients are enabled, and otherwise to the
pure-PyTorch fallback (``_cheri_conv_norm_cpu``). Numerically
equivalent up to floating-point error.


FusedDilatedConvNorm
--------------------

.. autoclass:: FusedDilatedConvNorm
   :members: forward
   :undoc-members:
   :show-inheritance:

   .. rubric:: Constructor

   .. automethod:: __init__

An ``nn.Module`` wrapper around :func:`fused_dilated_conv_norm`, held by
each :class:`CheriBlock` as ``block.conv``. It owns the depthwise weight
(``block.conv.conv_weight``) and adds nothing but module dispatch — the
kernel, its launches, and the numerics are identical to calling the
function directly.

Its purpose is to give attribution methods that discover their targets by
walking ``named_modules`` — DeepLIFT and SHAP in particular — a concrete
node to hook or substitute. Registering a handler for it is the caller's
job; the module is inert on its own, so an attribution run that does not
mention it behaves exactly as it did before this class existed.

.. note::

   The inference megakernel calls the fused op directly rather than
   through this submodule, so hooks registered on ``block.conv`` fire on
   the CPU and Triton training paths but **not** under ``no_grad`` on
   CUDA. Attribution runs are unaffected, since they need gradients and
   therefore take the training path.

.. warning::

   Do not confuse this with :class:`FusedDilatedConvNormFunc` below. The
   module is the hookable node in the tree; the ``Func`` is the
   ``torch.autograd.Function`` implementing the fused kernel that the
   module ultimately calls.


FusedDilatedConvNormFunc
------------------------

.. autoclass:: FusedDilatedConvNormFunc
   :members: forward, backward
   :undoc-members:

A custom ``torch.autograd.Function`` that fuses the 3-tap dilated
depthwise convolution and per-example layer normalization. User code
interacts with it through :func:`fused_dilated_conv_norm`,
:class:`FusedDilatedConvNorm` and :class:`CheriBlock`.


It has two sets of Triton kernels. The fixed-warp kernels run when ``x``
is float32, bfloat16 or float16, ``w`` is float32, the number of filters
is a multiple of 8 from 40 to 256 and ``C * L`` is a multiple of 16. The
autotuned kernels run for every other input, and for all of them under
Triton 3.8.


Fixed-warp kernels
~~~~~~~~~~~~~~~~~~

These live in ``cherimoya/_conv_norm_kernels.py``. They return the same
bits as the autotuned kernels do at the same ``num_warps``, which decides
the order each sum is added up in, but take it from a table, so the
result does not depend on which configuration a process timed as fastest.
They allocate no buffer the size of ``x`` besides the outputs.

* ``_forward_sums_kernel`` — stores each chunk's sum of the convolution
  and of its square, without storing the convolution.
* ``_apply_kernel`` — computes the convolution again and writes the
  normalized output, once.
* ``_backward_sums_kernel`` — stores each chunk's part of ``sum_dy`` and
  ``sum_dy_xhat``, defined below.
* ``_gradient_kernel`` — reads each chunk a few rows at a time, computes
  ``d_conv`` there and at the two neighboring taps, writes ``dx`` and
  adds up the chunk's part of ``dw``.
* ``_dx_rolling_kernel`` — computes ``dx`` alone, stepping along the
  length by the dilation so that each ``d_conv`` is computed once per
  program. It runs only on an H200, from the dilation at which it and a
  ``_gradient_kernel`` without ``dx`` were measured to be faster than the
  one kernel. The bits are the same either way.


Autotuned forward kernels
~~~~~~~~~~~~~~~~~~~~~~~~~

The forward pass runs three Triton kernels in sequence:

* ``_fwd_stats_kernel`` — runs over ``(N, num_chunks_of_L)``
  blocks. For each block it loads the three dilated taps, computes
  the convolved output and stores it into the output buffer ``y``,
  and stores the block's ``sum`` and ``sq_sum`` of the convolved
  values into ``(N, num_chunks)`` float32 buffers, which are then
  summed over the chunks in a fixed order.
* ``_fwd_finalize_kernel`` — runs over ``(N,)``: turns the per-example
  ``sum``/``sq_sum`` into ``mean``/``rstd`` with the
  ``eps=1e-3`` numerical stability constant.
* ``_fwd_apply_kernel`` — runs over ``(N, num_chunks_of_L)``: loads
  ``y`` in-place, subtracts the mean, multiplies by ``rstd``, writes
  back the normalized value.

Layer-norm statistics are always accumulated and stored in fp32 even
when ``y`` is bf16, which keeps the normalization numerically robust
under autocast.


Autotuned backward kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~

The backward pass also runs three Triton kernels in sequence and
**recomputes** the convolved output during the backward pass rather
than caching it from the forward — trading a small amount of FLOPS
for the activation memory of an extra ``(N, L, C)`` tensor:

* ``_bwd_stats_kernel`` — recomputes the conv output ``conv = x0*w0
  + x1*w1 + x2*w2``, stores it into a scratch buffer, and stores the
  block's part of two per-example reductions, summed over the chunks
  as in the forward: ``sum_dy`` and ``sum_dy_xhat`` (where ``xhat = (conv - mean) * rstd``). These are
  the two scalars the layer-norm backward needs.
* ``_bwd_apply_kernel`` — uses ``sum_dy`` and ``sum_dy_xhat`` to
  compute ``d_conv = (rstd/count) * (count*dy - sum_dy - xhat *
  sum_dy_xhat)`` for every position, and accumulates the depthwise
  weight gradient ``dw`` by computing ``d_conv * x{0,1,2}`` and
  reducing along the length axis. Per-block ``dw`` partials are
  written into a ``(N * num_chunks, 3 * C)`` buffer; the final
  ``dw`` is the sum over all partials (handled outside the kernel).
* ``_bwd_dx_kernel`` — applies the dilated transpose convolution to
  ``d_conv`` to produce ``dx``: at each position ``p``, ``dx[p] =
  d_conv[p] * w1 + d_conv[p + d] * w0 + d_conv[p - d] * w2`` (the
  three terms each masked at the sequence ends).

The first call on a given ``(C, L)`` shape triggers Triton autotune.
The benchmarking trials do not change the gradient that call returns:
``_bwd_apply_kernel`` declares ``restore_value`` for the scratch
buffer it overwrites, so no warmup is needed before reading gradients.


Autotune configuration space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The autotuned forward stats kernel and the three backward kernels
(``_bwd_stats_kernel``, ``_bwd_apply_kernel``, ``_bwd_dx_kernel``)
are autotuned over the cartesian product of:

* ``num_warps``: 4, 8, 16
* ``num_stages``: 2, 3, 4, 5

with the autotune key set to ``(C, L)``. ``BLOCK_C`` is set to
``triton.next_power_of_2(C)`` per call (so it adapts to the
actual channel width); ``BLOCK_L`` is fixed at 64.

The inference megakernel's stats kernel uses the same warp/stage grid,
keyed on ``(C, L, WRITE_Y)``. Its normalization-plus-MLP kernel
autotunes over ``BLOCK_M`` in 32, 64, 128, ``BLOCK_HK`` (the hidden
width tile) in 16, 32, 64, ``num_warps`` in 4, 8 and ``num_stages`` in
2, 3, 4, keyed on ``(C, H, RECOMPUTE_CONV)``, with the
``prune_configs_by={'early_config_prune': ...}`` callback keeping the
hidden tile a divisor of ``expansion * n_filters``. On an H200 both
kernels take fixed settings instead, from ``_FWD_INF_H200_SETTINGS`` for
the second, when it has an entry for the width, and from
``_FWD_INF_H200_SINGLE_SETTINGS`` for a batch of one with more than 128
filters. They run at the speed of the autotuned settings without the
autotuning: the first call of the default model took 5 seconds rather
than 47 with an empty Triton cache.


Training function
-----------------

In training mode on a CUDA GPU, with gradients enabled, a block runs as
one differentiable function instead of through its submodules. The
functions live in ``cherimoya/_block_kernels.py`` and are not part of the
public API, but the behavior is observable:

* It keeps the block's input and two sums per example for the backward,
  and computes everything else again. The module path keeps six tensors
  the size of the input.
* It runs for float32, bfloat16 and float16 inputs with 16 to 256
  filters and an ``expansion`` of 1 to 4, on NVIDIA GPUs of compute
  capability 8.0 (Ampere) or newer. Other blocks use the module path.
* Hooks need the submodules, so a block with a hook on any of them, or
  with one replaced by another type, uses the module path. So does
  evaluation mode, which attributions run in.
* It adds up the same terms as the module path in another order, so the
  two differ by floating-point rounding. :doc:`/architecture` gives the
  error of each against float64.
* A second derivative through it raises an error, as it does through the
  module path on a GPU. Move the model and its input to the CPU for
  Hessians and gradient penalties.

:class:`~cherimoya.Cherimoya` runs its stem and its profile head as
matrix products under the same conditions, when no module of the model
has a hook, the input needs no gradient and the output channels times the
75 taps are at most 1,024. The head is only computed at the positions the
model returns, and the last block's output only where the two heads read
it.

* ``_block_forward_kernel`` — the normalized convolution, both linear
  layers, the GELU and the residual, without writing the hidden layer to
  memory. Above 128 filters it runs out of registers, and separate
  products are used.
* ``_hidden_kernel`` — in the backward, the GELU and its gradient, in
  place, and the two sums the normalization's backward needs, taken over
  the hidden layer.
* ``_block_gradient_kernel`` — ``dx``, with the residual's gradient
  added, and ``dw``, stepping along the length by the dilation.

The matrix products of the backward run in cuBLAS.


Inference megakernel
--------------------

When ``torch.is_grad_enabled()`` is ``False``, the MLP hidden width
is a multiple of 16 and the block has at least 16 filters, the Cheri
Block dispatches to a fused
inference megakernel that performs conv + norm + MLP + residual in
two GPU passes rather than four separate ops. The implementation
lives under the ``_fwd_inf_`` prefix in
``cherimoya/cheri.py``. It is not part of the public API, but the
behavior is observable:

* The bf16 cast of the linear weights is materialized at ``.eval()``
  time as three non-persistent buffers (``_w1_eval_bf16``,
  ``_w2_eval_bf16``, ``_w2_eval_native``) so it lives outside the
  compiled forward and survives ``torch.compile`` cudagraph
  replays. Calling ``.train(True)`` clears the cache, but the block keeps
  its memory for the next ``.eval()``, so that a CUDA graph finds the
  weights where they were;
  ``load_state_dict`` while in eval mode refreshes it via a post-hook.
* The buffers are registered with ``persistent=False`` and so are
  **not** part of the state dict.
* Writing a weight in place while the block is in eval mode — an
  optimizer step, a hand-edited tensor, an :class:`~cherimoya.EMA`
  swap — leaves those buffers holding the previous weights. The block
  detects this by comparing the weights' ``Tensor._version`` against
  the values recorded when the cache was built, and falls back to an
  inline cast. Calling ``.eval()`` again rebuilds the cache and
  restores the fast path. Code compiled with ``torch.compile`` skips the
  check and trusts the cache. :class:`~cherimoya.Cherimoya` rebuilds the
  stale caches of all its blocks, including those inside other modules,
  before each call, but a block compiled and called on its own needs
  ``.eval()`` after such a write.
* If the inference path is reached under ``no_grad`` *without* a
  prior ``.eval()`` call, the megakernel still fires correctly; it
  just recomputes the bf16 cast inline per call. See
  :doc:`/benchmarks` for the per-call cost.
* The path produces outputs that differ from the training Triton
  path by at most 1.1e-04 max-abs on the default model's profile
  logits at fp32 (largest magnitude 0.36), 2.4e-04 under fp16 autocast and
  2.0e-03 under bf16 autocast. See :doc:`/architecture` for the
  measurement.
