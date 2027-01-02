Saving and Loading Models
=========================

.. code-block:: python

   from cherimoya import Cherimoya

   model = Cherimoya(n_filters=128, n_layers=9)
   # ... train ...
   model.save("my_model.torch")

   model = Cherimoya.load("my_model.torch")                  # on the CPU
   model = Cherimoya.load("my_model.torch", device="cuda")   # on a GPU

The file is a dictionary with the arguments that build the model (``config``) and its
parameters (``state_dict``), so loading it does not depend on how the source is
organized, and it is read with PyTorch's safe ``weights_only=True``. Settings of a
run, ``compile``, ``compile_mode`` and ``random_state``, are not in it. Give the first
two to :meth:`~cherimoya.Cherimoya.load`.

The `CATv1 <https://huggingface.co/programmable-genomics/CATv1>`_ models are files of
this format too.


What a trained model holds
--------------------------

:func:`cherimoya.training.fit`, and so ``cherimoya fit``, writes two models:

* ``{name}.torch``, from the epoch with the highest validation count Pearson.
* ``{name}.final.torch``, from the end of the training.

.. important::

   Both hold the **EMA weights**, a moving average of the weights over the training,
   and not the weights of the last step. The validation measures in the log are those
   of the EMA weights too.

``{name}.resume.ckpt``, which a fit with ``resume`` keeps while it runs, is not a
model, and ``load`` does not read it; see :ref:`resuming-a-fit`.


State dict keys are frozen
--------------------------

One key does not match the module tree. The convolution's weight is the parameter
``blocks.N.conv.conv_weight``, but its key in the state dict is
``blocks.N.conv_weight``:

.. code-block:: python

   >>> [n for n, _ in model.named_parameters() if 'conv_weight' in n][:1]
   ['blocks.0.conv.conv_weight']
   >>> [k for k in model.state_dict() if 'conv_weight' in k][:1]
   ['blocks.0.conv_weight']

The keys are what every trained model and every version of the package share, so they
stay as they are while the modules can change. Loading accepts either. Assign to
``block.conv.conv_weight`` to change the parameter, since ``block.conv_weight`` is
read-only.


Compatibility
-------------

Models saved by version 0.1.0 or later load in later versions as long as the arguments
of :class:`~cherimoya.Cherimoya` keep their names. If a version renames one, rename it
in ``config`` before loading. Files that ``torch.save(model, ...)`` wrote before 0.1.0
cannot be loaded.
