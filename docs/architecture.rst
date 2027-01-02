Architecture
============

Cherimoya predicts genomic profiles and counts from DNA sequence with a
convolutional backbone in the style of ConvNeXt. This page describes the model,
the implementations that run it, the loss and the training. :doc:`adapting`
explains how to change them, and :doc:`benchmarks` has measured speeds.


Model overview
--------------

.. image:: ../imgs/cheri-model.png
   :align: center
   :alt: Cherimoya model architecture

|

1. **Input stem**. A convolution (``kernel_size=21``, padding 10) from the 4
   channels of the one-hot encoded sequence to ``n_filters`` channels, and a
   GELU.

2. **Backbone**. ``n_layers`` Cheri Blocks with dilations ``1, 2, 4, …,
   2^(n_layers-1)``, which operate on channels-last ``(N, L, C)`` activations.

3. **Output heads**. A convolution (``kernel_size=75``, padding 37) predicts the
   profile over the output window, with a channel for each signal channel. A
   linear layer on the mean of the backbone's features over the output window
   predicts the log-counts, with one value for each signal *group*, so
   the two strands of a pair share a count.

The default model has 128 filters, 9 layers and about 610K parameters.

**Trimming and receptive field.** The output window is ``trimming`` positions
shorter than the input on each side. The default is
``46 + sum(2**i for i in range(n_layers))``, which is 557 for 9 layers and takes
2114 bp to 1000 bp. The stem reaches 10 bp to each side, the dilated stack 511
and the profile head 37, so the receptive field is ``2 * 558 + 1`` = **1117
bp**. As 558 is one more than the trimming, the outermost output position on
each side reads one base of zero padding, and the other 998 have full context.
The constant stays at 46 because changing it would change the output window of
every model.

This is the field of the convolutions. The normalization of each block is over
the whole example, so every position also has a small effect on every other
through its mean and variance.


The Cheri Block
---------------

.. image:: ../imgs/cheri-block.png
   :align: center
   :alt: Cheri Block architecture

|

A block takes and returns ``(N, L, C)`` activations:

1. **Dilated depthwise convolution** over the positions
   ``(i - dilation, i, i + dilation)``, zero padded, with one weight per channel
   and tap.

2. **Normalization over the example.** One mean and one variance are computed
   over all ``L * C`` values of each example, in float32 whatever the precision
   of the rest.

3. **MLP.** A linear layer from ``C`` to ``expansion * C`` channels, a GELU (the
   ``tanh`` approximation), and a linear layer back to ``C``.

4. **Residual connection.** The result is multiplied by the constant
   ``residual_scale`` and added to the input of the block.

.. code-block:: python

   def forward(self, X):
       X_conv = self.conv(X)
       X_mlp = self.linear2(self.activation(self.linear1(X_conv)))
       return X + X_mlp * self.residual_scale

``conv_weight`` has shape ``(3, C)`` and the linear weights ``(expansion * C,
C)`` and ``(C, expansion * C)``. No layer of a block has a bias.
:doc:`api/cheri` documents the modules.

**Initialization.** Every weight is drawn from ``trunc_normal_(std=0.02)``, and
the biases of the stem and the heads are zero. With the residual scale of 0.15,
each block changes its input little at the start of training, which keeps deep
stacks stable.


.. _forward-paths:

Four forward paths
------------------

A block has four implementations, and chooses one at every call:

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - Path
     - When
     - What it is
   * - **CPU fallback**
     - The input is on the CPU, or there is no Triton.
     - PyTorch operations, which are the reference for the tests.
   * - **Training function**
     - In training mode with gradients, on an NVIDIA GPU of compute capability
       8.0 or later (Ampere), with 16 to 256 filters and an ``expansion`` of 1
       to 4, and no replaced layer or hook in the block.
     - The whole block as one differentiable function, which keeps only the
       block's input for the backward pass.
   * - **Training kernel**
     - On a GPU otherwise, such as with gradients in evaluation mode.
     - A Triton kernel for the convolution and normalization, forward and
       backward. The MLP is PyTorch operations.
   * - **Inference megakernel**
     - On a GPU without gradients, with at least 16 filters,
       ``expansion * n_filters`` a multiple of 16, and no replaced layer or hook
       in the block.
     - Triton kernels for the whole block. For float32 input, the MLP's
       products are in bfloat16.

Around the blocks, the model runs the stem and the profile head as matrix
products on a GPU, in training and without gradients, when neither has a hook
or a replaced module. On the CPU without gradients, a model in float32 runs all
of its blocks as one function, a few sequences at a time, unless a layer has
been replaced or has a hook. :doc:`adapting` lists what each path needs from a
model.

A checkpoint runs through any of the paths. They compute the same function but
do not agree bitwise, because they add in different orders and round at
different places:

.. list-table:: Max-abs difference on the profile logits, default model
   :header-rows: 1

   * - input dtype
     - CPU vs training kernel
     - CPU vs megakernel
     - training kernel vs megakernel
   * - fp32
     - 1.1e-04
     - 2.7e-05
     - 1.1e-04
   * - fp16 (autocast)
     - 3.0e-04
     - 2.9e-04
     - 2.4e-04
   * - bf16 (autocast)
     - 2.1e-03
     - 2.2e-03
     - 2.0e-03

These were measured over a batch of 4 random sequences of 2114 bp, worst of
three seeds. The largest profile logit has a magnitude of 0.36. The training
function differs from each of the other three by at most 1.2e-04 in fp32,
3.0e-04 in fp16 and 2.1e-03 in bf16.
The reduced precisions are those of ``torch.autocast``.
Converting the model with ``model.to(dtype)`` instead raises the differences of
the megakernel to about 3e-2 in bf16 and 4e-3 in fp16.

Against a float64 reference, over 50 trained models in float32 at a batch size
of 2, the median relative error of the profile logits is 2.5e-04 with the
training function and 2.3e-04 with the training kernel, and that of the
gradients 5.3e-04 and 4.6e-04. The difference comes from the stem and the
profile head, whose matrix products use TF32, which cuDNN does not for every
shape.


Customizing the backbone
------------------------

The blocks are a ``torch.nn.ModuleList``, so a subclass can replace them with
any module that maps ``(N, L, C)`` to the same shape. See :doc:`adapting`.


.. _loss-design:

Loss design
-----------

Each signal group contributes one profile loss and one count loss, however many
channels it has.

* **Profile loss**: a multinomial negative log-likelihood (MNLL) over the
  group's channels and positions together. The logits of a stranded pair are
  normalized by one ``log_softmax`` over both strands, so the balance between
  the strands is part of what is trained. Normalizing each strand on its own
  would leave the balance free, and a model could put nearly all of a group's
  signal on one strand.

* **Count loss**: the squared error between the predicted log-count and
  ``log(1 + total)``, where the total is over the group's channels.

The losses are combined with **Kendall-Gal uncertainty weighting**. ``lw0`` and
``lw1`` hold a learned weight per group for the profile and the count loss, and
start at one:

.. code-block:: python

   w0 = 1.0 / (2.0 * model.lw0 ** 2)           # shape (len(signal_groups),)
   w1 = 1.0 / (2.0 * model.lw1 ** 2)
   loss = (w0 * profile_loss).sum() + (w1 * count_loss).sum()
   loss += (torch.log(model.lw0) ** 2).sum()   # keep the weights from zero
   loss += (torch.log(model.lw1) ** 2).sum()

When the mean of ``|grad(lw0)|`` is below 1 at the end of an epoch, both are
frozen. They then stay in the loss as constants, without the last two terms.
The ``loss_weights`` setting (see :doc:`cli`) uses constants from the start.


.. _training-strategy:

Training strategy
-----------------

**Three optimizers.** Each parameter goes to one of them by its shape and name:

.. list-table::
   :header-rows: 1
   :widths: 14 56 15 15

   * - Optimizer
     - Parameters
     - Learning rate
     - Weight decay
   * - Muon
     - Those with two dimensions and ``weight`` in their name, except
       ``linear.weight`` (the count head) and any with ``conv_weight`` in the
       name. In the default model these are the two linear layers of each block.
     - 0.025
     - 0.03
   * - SGD, with a momentum of 0.9
     - ``lw0`` and ``lw1``, by name.
     - 0.001
     - 0.0
   * - AdamW
     - Everything else: the convolutions, the count head and the biases.
     - 0.001
     - 0.0

**Schedule.** The learning rates rise linearly from 1% of their value over
``n_warmup_epochs`` epochs. Those of Muon and AdamW then follow a cosine down to
``1e-5`` at the last epoch, and that of SGD stays constant. Stopping early does
not change the schedule, so the learning rates are then still above the floor.

**EMA weights.** An exponential moving average of the parameters
(:class:`~cherimoya.cherimoya.EMA`, with a decay of 0.999) is updated after each
step. Validation uses it in place of the live weights, and both saved models
contain it.

**Best model.** ``{name}.torch`` is from the epoch with the highest validation
count Pearson, averaged over the signal groups.

**How these were chosen.** The layout of the block, the dilations, the expansion
and residual scale, the split of the optimizers and their settings come from
large-scale automated searches over many configurations rather than from hand
tuning.


.. _reproducibility:

Reproducibility
---------------

``random_state`` seeds the initialization of the model, which uses a
``torch.Generator`` of its own, and the sampler. The examples are a function of
the seed, the epoch and the position in it, so two runs with one seed draw the
same examples in the same order, with any ``num_workers``.

``cherimoya fit`` uses a seed of 0 by default, so running a JSON again rebuilds
the same model rather than giving an independent replicate; change the seed for
that. With ``null``, a seed is drawn, printed, and written into the evaluate
JSONs, so that the run can still be repeated.

**On the CPU**, two runs with the same seed are bitwise identical, in separate
processes and at different ``torch.set_num_threads`` values.

**On a GPU**, repeated passes over the same input in one process are bitwise
identical, but separate processes can differ. The default
``compile_mode="max-autotune"`` has ``torch.compile`` time several kernels for
some operations and keep the fastest, and different kernels round differently.
Runs with one seed then start from the same weights, see the same examples and
diverge, slightly at each step and more with every epoch. They are statistically
equivalent models, not the same model.

To repeat a training run on a GPU, set ``"compile_mode": "default"`` in
the ``fit`` JSON. The model is still compiled, but ``torch.compile``
chooses kernels by fixed rules. On H200s with PyTorch 2.16, two whole
trainings of the default model on ATAC-seq data, in separate processes,
had identical weights and metrics in bfloat16 (20 epochs) and in float32
(24 epochs). A training step of that model at a batch size of 64 took
5.20 rather than 5.10 ms in bfloat16 and 8.87 rather than 8.63 ms in
float32. Nothing guarantees identical runs on a GPU: cuDNN
(``torch.backends.cudnn.benchmark`` is on), and Triton for some widths (see
:doc:`api/cheri`), still choose kernels by timing them, and another GPU or
PyTorch version can round differently. If you need that guarantee, use the CPU.

**The number of devices** does not change which examples a step sees, as each
device takes a slice of the same global batch. It does change the size of the
batch that each device runs, on which the kernels chosen at TF32 and bf16
precision depend. A run on several GPUs therefore differs from the same seed on
one GPU from the first step, by the precision of those kernels, and the
difference grows through training as it does between two runs on one GPU.
