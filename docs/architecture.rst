Architecture
============

Cherimoya is a compact convolutional architecture for predicting genomic
profile data from DNA sequence. It pairs a ConvNeXt-style backbone with
custom Triton GPU kernels and a training recipe designed for stability
on noisy high-throughput genomics signals.

This page describes the model, the Cheri Block, the four forward
paths, the loss design, and the training strategy. For measured
runtimes see :doc:`benchmarks`.


Model overview
--------------

.. image:: ../imgs/cheri-model.png
   :align: center
   :alt: Cherimoya model architecture

|

The model consists of three stages.

1. **Input stem**. A 1D convolution (``kernel_size=21``, padding 10)
   maps the one-hot encoded DNA sequence (4 channels) into
   ``n_filters`` channels, followed by a GELU non-linearity. Default
   ``n_filters`` is 128.

2. **Cheri-block backbone**. A stack of ``n_layers`` (default 9) Cheri
   Blocks with exponentially increasing dilation rates ``1, 2, 4, …,
   2^(n_layers-1)``. The blocks operate in channels-last layout
   ``(N, L, C)`` and are the heart of the model.

3. **Output heads**. A 75-bp convolution (``kernel_size=75``, padding
   37, i.e. length-preserving) produces the profile prediction over the
   trimmed output window — one channel per signal channel
   (``sum(signal_groups)`` total). The 75-bp kernel gives the profile
   head a local receptive field, letting it smooth and aggregate
   backbone features rather than projecting each position independently. A linear layer over the
   mean-pooled backbone features (also restricted to the trimmed output
   window) produces the count prediction — one prediction per signal
   *group* (``len(signal_groups)`` total). A stranded ``(+, -)`` pair is
   one group, so its two strands share a single count target.

The default 9-layer, 128-filter model has roughly 610K parameters. The
default input window is 2114 bp and the default output window is 1000
bp; the difference (557 bp on each side) is the ``trimming`` and equals
``46 + sum(2**i for i in range(n_layers))`` by default, where the
dilated-conv sum is ``1 + 2 + 4 + … + 256 = 511`` for the default
9-layer model.

The convolutional receptive field is slightly wider than that. The
21-bp input stem reaches 10 bp each side, the dilated stack another
511, and the 75-bp profile head another 37, for a half-width of
``10 + 511 + 37 = 558`` and a full receptive field of **1117 bp**. The
trimming constant is ``46`` rather than ``47``, so ``trimming`` is 557
against a half-width of 558 and the outermost output position on each
side reads one base of zero padding. The other 998 of the 1000 output
positions have full context. The constant is not changed: that would
change every model's output window.


The Cheri Block
---------------

.. image:: ../imgs/cheri-block.png
   :align: center
   :alt: Cheri Block architecture

|

Each Cheri Block performs the following operations on an input of shape
``(N, L, C)``:

1. **3-tap dilated depthwise convolution**. Reads from positions
   ``(i - dilation, i, i + dilation)`` for each output position ``i``,
   with zero padding outside the sequence. One scalar weight per channel
   per tap, so the convolution has ``3 * C`` parameters.

2. **Per-example layer normalization**. Mean and variance are computed
   across the full ``(L, C)`` plane for each example (i.e. one
   normalization statistic pair per example, computed in fp32). The
   conv and norm are fused into a single Triton kernel; see
   :doc:`api/cheri`.

3. **Expansion projection**. A linear layer mapping ``C →
   expansion * C`` with no bias. ``expansion`` defaults to 2.

4. **GELU**. The ``tanh``-approximate variant.

5. **Contraction projection**. A linear layer mapping
   ``expansion * C → C`` with no bias.

6. **Residual connection with fixed scale**. The MLP output is scaled
   by a fixed constant ``residual_scale`` (default 0.15) and added
   back to the input. The small constant keeps the residual path
   near-identity at initialization, which stabilizes training of deep
   stacks.

In code:

.. code-block:: python

   def forward(self, X):
       X_conv = self.conv(X)
       X_mlp = self.linear2(self.activation(self.linear1(X_conv)))
       return X + X_mlp * self.residual_scale

``self.conv`` is a :class:`~cherimoya.cheri.FusedDilatedConvNorm`, a thin
``nn.Module`` around :func:`~cherimoya.cheri.fused_dilated_conv_norm` that
exists so attribution methods walking the module tree have a node to hook.
The depthwise weight lives on it, at ``block.conv.conv_weight``;
``block.conv_weight`` remains as a read-only alias. Note that the
inference megakernel calls the fused op directly rather than through the
submodule, so a hook on ``block.conv`` fires on the CPU and training
paths but **not** under ``no_grad`` on CUDA.

The conv weight has shape ``(3, C)``; the linear weights have shapes
``(expansion * C, C)`` and ``(C, expansion * C)``. None of the layers in
a Cheri Block has a bias term.


Parameter initialization
------------------------

Every weight in the model — the input stem convolution, every Cheri
Block's depthwise conv and two linear projections, the 75-bp profile
head, and the count-head linear layer — is initialized with
``trunc_normal_(std=0.02)``. The biases that exist (input stem, profile
head, count head) are zero-initialized. The Cheri Block layers
themselves have no biases. The Kendall-Gal loss-weight tensors
``lw0`` and ``lw1`` are both shape ``(len(signal_groups),)`` — one
uncertainty weight per signal group on each side of the profile /
counts split — and are initialized to ones.

This small fixed init combined with the fixed ``residual_scale=0.15``
on each Cheri Block keeps the per-block contribution to the residual
stream small at step 0, so the loss landscape near initialization is
close to the identity-prediction landscape rather than a noisy
high-variance one.


Four forward paths
------------------

The Cheri Block has four forward implementations that produce
numerically equivalent output, dispatched automatically per-call:

* **CPU fallback** on CPU input (pure PyTorch, differentiable,
  reference for the test suite).
* **Training function** on CUDA in training mode with gradients enabled,
  when no submodule of the block has a hook or has been replaced
  (``_block_kernels.BlockFunc`` runs the whole block as one
  differentiable function and keeps only its input for the backward).
* **Training Triton kernel** on CUDA with gradients enabled otherwise,
  such as for attributions in evaluation mode
  (``FusedDilatedConvNormFunc`` fuses conv + norm; the MLP runs as
  standard PyTorch ops).
* **Inference megakernel** on CUDA when ``torch.is_grad_enabled() ==
  False`` and ``expansion * n_filters % 16 == 0`` (fuses
  conv + norm + MLP + residual; bf16 dot products in the MLP). Around the
  blocks, the stem and its GELU are one kernel and the profile head is a
  matrix product; see :doc:`api/cheri`.

All of them compute the same function, and a trained checkpoint runs
through any of them, but they do not agree bitwise -- the differences
below are what a stack of nine blocks accumulates from a different
reduction order and, at reduced precision, a different rounding.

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

Measured on the default 9-layer, 128-filter model over a batch of 4
random one-hot sequences of 2114 bp, worst of three seeds. The largest
profile logit has a magnitude of 0.36. The training function differs from
each of the other three by at most 1.2e-04 in fp32, 3.0e-04 in fp16 and
2.1e-03 in bf16. Low precision is exercised with ``torch.autocast``
rather than by casting the model, since the count head casts its input
to fp32. Against a float64 reference, over 50 trained
models in float32 at a batch size of 2, the median relative error of the
profile logits is 2.5e-04 with the training function and 2.3e-04 with the
training kernel, and that of the gradients 5.3e-04 and 4.6e-04. The
difference comes from the stem and the profile head, whose matrix products
use TF32, which cuDNN does not for every shape.

On the CPU without gradients, in float32, a :class:`~cherimoya.Cherimoya`
model runs all of its blocks as one function rather than calling each. It
takes a few sequences at a time and reuses its buffers. With 16 threads,
the default model took 5.0 ms per sequence at a batch size of 64, against
20.9 ms through its blocks and 10.0 ms with those compiled. Its error
against float64 is about that of the blocks. Autocast, a hook on a layer, a
replaced layer and a ``torch.func`` transform each make the model call its
blocks.

For the kernel-level implementation, the autotune config space, and
the inference-megakernel weight-cache details, see :doc:`api/cheri`.


Customizing the backbone
------------------------

The :class:`~cherimoya.Cherimoya` model is a thin shell around a
``torch.nn.ModuleList`` of :class:`~cherimoya.CheriBlock` instances.
To swap the block for a different module, subclass and replace the
``self.blocks`` list in ``__init__``:

.. code-block:: python

   class MyVariant(Cherimoya):
       def __init__(self, *args, **kwargs):
           super().__init__(*args, **kwargs)
           self.blocks = torch.nn.ModuleList([
               MyBlock(self.n_filters, 2 ** i)
               for i in range(self.n_layers)
           ])

The forward pass calls each block as ``X = self.blocks[i](X)`` with
``X`` in channels-last layout ``(N, L, C)``. The block must accept
and return the same shape. The rest of the model (input stem, profile
head, count head, EMA, three-way optimizer routing) is unchanged.

The Muon routing rule is shape-based but name-aware: a parameter goes
to Muon iff ``ndim == 2 and "weight" in name and name != "linear.weight"
and "conv_weight" not in name``. The name-based exclusions peel off
the count head and the per-block ``conv_weight`` (the latter lives on
the depth-wise dilated path, not a projection matmul, so AdamW handles
it). That last test is a substring rather than an exact match, which is
what keeps it matching now that the parameter is named
``blocks.N.conv.conv_weight`` in ``named_parameters()``. Separately,
``lw0`` and ``lw1`` are routed to SGD by exact name
match. Any 2D projection weight inside a custom block will go to Muon
automatically. ``fit`` needs at least one, as an optimizer without
parameters raises a ``ValueError``. Override this in your own training script if you want
different routing.


Loss design
-----------

Cherimoya uses a two-component loss, both terms pooled per signal
group so every modality contributes equally regardless of channel
count:

* **Profile loss**: One multinomial negative log-likelihood (MNLL)
  per signal group, normalized **jointly** across the group's channels
  and length — the group's channels are concatenated, a single
  ``log_softmax`` is taken over the flattened ``channels * length``
  axis, and one MNLL is computed against the group's counts. A stranded
  ``(+, -)`` pair is therefore scored as a single distribution over
  both strands, so the relative magnitude between the two strands is
  part of the trained objective (a per-channel normalization would
  leave it a free gauge and let the model collapse a group's signal
  onto one strand at inference). An unstranded track reduces exactly to
  a per-length multinomial.

* **Counts loss**: ``log1pMSE`` between predicted log counts and
  ``log(1 + total_counts)``, computed per signal *group*. A stranded
  ``(+, -)`` pair contributes a single per-group count target equal
  to the sum of both strands' counts.

These are combined using **Kendall-Gal uncertainty weighting** with
two learnable weight tensors both shape ``(len(signal_groups),)``:
``lw0`` weights the per-group profile loss and ``lw1`` weights the
per-group count loss. For single-task models (``signal_groups=[1]``)
both collapse to shape ``(1,)``.

.. code-block:: python

   w0 = 1.0 / (2.0 * model.lw0 ** 2)           # shape (len(signal_groups),)
   w1 = 1.0 / (2.0 * model.lw1 ** 2)           # shape (len(signal_groups),)
   loss = (w0 * profile_loss).sum() + (w1 * count_loss).sum()
   loss += (torch.log(model.lw0) ** 2).sum()   # dropped once frozen
   loss += (torch.log(model.lw1) ** 2).sum()

The log-squared regularizer prevents either weight from running to
zero. Once the per-element gradient becomes negligible
(``|grad(lw0)|.mean() < 1`` at the end of an epoch — averaging keeps
the threshold independent of the number of tracks), both tensors are
frozen for the rest of training: they stay in the loss as constants,
the regularizer is dropped, and their optimizer stops stepping. With
fixed ``loss_weights`` (see :doc:`cli`) the learned weights are
replaced by constants from the start.


Training strategy
-----------------

**Three optimizers.** Parameters are routed between three optimizers
based on shape and naming:

* **Muon** receives every 2D parameter whose name contains
  ``"weight"``, except the count head's ``"linear.weight"`` and the
  depthwise ``conv_weight`` inside each Cheri Block. In practice this
  is the two dense layers inside each Cheri Block.
* **SGD** with momentum 0.9 receives the loss-weight tensors ``lw0``
  and ``lw1``.
* **AdamW** receives everything else: the input/output convolutions,
  the depthwise conv weight inside each Cheri Block, the count head's
  linear layer and the bias terms.

Default learning rates and weight decays:

.. list-table::
   :header-rows: 1
   :widths: 20 20 20

   * - Optimizer
     - Learning rate
     - Weight decay
   * - Muon
     - 0.025
     - 0.03
   * - AdamW
     - 0.001
     - 0.0
   * - SGD (lw)
     - 0.001
     - 0.0

**Schedule.** Muon and AdamW use a ``LinearLR`` warmup of
``n_warmup_epochs`` epochs (starting from 1% of the target LR)
followed by a ``CosineAnnealingLR`` decay over the remaining
``max_epochs - n_warmup_epochs`` epochs down to ``1e-5``, chained
with ``SequentialLR``. The SGD optimizer over ``lw0`` / ``lw1`` uses
the same warmup but then holds at a constant rate for the rest of
training rather than decaying.

**EMA at evaluation.** During training the model maintains an
:class:`~cherimoya.cherimoya.EMA` shadow of every floating-point
parameter with decay 0.999. After each optimizer step the EMA is
updated. At validation the shadow weights are swapped into the model
(``apply_shadow``), validation runs, and the original weights are
restored (``restore``). The model file saved as ``best`` and the
``.final.torch`` checkpoint contain the EMA-applied weights.

**Best-model selection.** The best checkpoint is the one with the
highest validation count Pearson correlation. ``early_stopping`` is
``None`` by default, so training runs the full ``max_epochs`` and the
best checkpoint is taken from all of them. Set it to an integer to
stop once that count Pearson has not improved for that many
consecutive epochs. Note that the learning rate schedule is built
over ``max_epochs``, so stopping before then leaves the cosine decay
partway through rather than at its ``1e-5`` floor.

.. _reproducibility:

**Reproducibility.** ``random_state`` seeds both halves of a training
run. The model's initialization is drawn from a local
``torch.Generator``, so a given seed fixes the starting weights
whatever the global RNG has been set to. The peak/negative sampler
(:class:`~cherimoya.io.PeakNegativeSampler`) is a pure function of
``(random_state, epoch, idx)``, so two runs with the same seed draw the
same examples in the same order, and ``num_workers > 1`` is a pure
speed optimization — it does not change the batch sequence.

``cherimoya fit`` seeds with ``random_state = 0`` by default. Rerunning
an unchanged JSON therefore rebuilds the same model rather than giving
an independent replicate; vary the seed to get replicates. Setting it
to ``null`` does not turn seeding off — a seed is drawn, printed, and
written into the generated evaluate JSONs, so a run made without
planning to repeat it can still be repeated.

On CPU two runs with the same seed are bitwise identical, in separate
processes and at different ``torch.set_num_threads`` values.

On a GPU, repeated passes over the same input in one process are bitwise
identical: the training kernels add up their sums over chunks of the
length in a fixed order. For most widths (see :doc:`api/cheri`) those
kernels also use the same configuration in every process. Separate
processes can still differ, because the default
``compile_mode="max-autotune"`` has ``torch.compile`` time several
kernels for some operations and keep the fastest, and different kernels
round differently. Runs with the same seed then start from the same
weights, see the same examples and diverge. A single step differs only in
the last bits, but training compounds that difference, so the gap between
two runs grows with the number of epochs. They remain statistically
equivalent models, not the same model.

To repeat a training run on a GPU, set ``"compile_mode": "default"`` in
the ``fit`` JSON. The model is still compiled, but ``torch.compile``
chooses kernels by fixed rules. On H200s with PyTorch 2.16, two whole
trainings of the default model on ATAC-seq data, in separate processes,
had identical weights and metrics in bfloat16 (20 epochs) and in float32
(24 epochs). A training step of that model at a batch size of 64 took
5.20 rather than 5.10 ms in bfloat16 and 8.87 rather than 8.63 ms in
float32. Nothing guarantees identical runs on a GPU: cuDNN
(``torch.backends.cudnn.benchmark`` is on), and Triton for some widths,
still choose kernels by timing them, and another GPU or PyTorch version
can round differently. If you need that guarantee, use the CPU.

The number of devices does not change which examples a step sees:
with ``devices`` greater than 1, each device takes a contiguous slice
of the same global batch (:class:`~cherimoya.io.ShardedEpochSampler`)
and DDP averages the gradients. It does change the batch each device
runs, and on GPUs the kernels chosen at TF32 and bf16 precision
depend on the batch size, so a run on several GPUs differs from the
same seed on one GPU from the first step, at the precision of those
kernels. The difference then grows through training as it does
between two one-GPU runs.


How these choices were made
---------------------------

Both the architecture (block layout, dilation schedule, expansion
factor, residual scale, normalization placement) and the training
recipe (optimizer split, learning rates, weight decays, warmup
length, EMA decay) were arrived at via large-scale, agent-driven
exploration of the design space rather than hand tuning. The
numbers reported on this page are the converged settings; they are
not arbitrary defaults but the result of automated search across
many candidate configurations.


Stability-first defaults
------------------------

A handful of choices keep deep stacks well-behaved during training:

* **Fixed residual scale** at initialization (``0.15``) keeps the
  residual path near-identity, so the loss landscape at step 0 is
  close to the input distribution.
* **No biases** inside Cheri Blocks (conv, ``linear1``, ``linear2``).
  Bias is only used in the input/output convolutions and the count
  head.
* **Low weight decay** on Muon-routed weights at the level of the
  optimizer's effective update (Muon uses orthogonalization, which is
  scale-invariant; ``muon_wd=0.03`` is a small safety margin).
* **Linear warmup** from 1% of the target LR over ``n_warmup_epochs``
  epochs (default 2) before cosine decay.
* **fp32 norm statistics** in the layer-norm step, even when the rest
  of the forward runs in bf16.
