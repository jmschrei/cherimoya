Troubleshooting and FAQ
=======================

The most common things that go wrong on a first Cherimoya run, with
the symptom each one produces and what to change. See :doc:`glossary`
for any unfamiliar terms.


Is my dataset big enough?
-------------------------

Two related questions: how many peaks, and how deep a library?

**Peaks.** Cherimoya trains comfortably on tens of thousands of
peaks. As a rough guide:

* Fewer than ~2,000 peaks → expect underfitting; consider transfer
  learning or pooling related experiments instead.
* 2,000–10,000 peaks → workable but on the edge; reduce
  ``n_filters`` to 48–64 and watch the validation count Pearson
  carefully.
* 10,000+ peaks → default configuration is appropriate.
* 50,000+ peaks → no special handling needed; larger models
  (``n_filters=192`` or ``256``) become worth trying.

**Library depth.** Cherimoya needs enough reads per peak that the
profile MNLL is informative. As a rough guide:

* Fewer than ~50 reads per peak → MNLL is dominated by noise;
  ``count_pearson`` may still be meaningful but profile-shape
  metrics will be flat.
* Hundreds of reads per peak → normal regime.
* Thousands of reads per peak → ATAC/DNase-style; in this regime
  the model is signal-limited, not data-limited.

If your library is below the lower threshold, the cheapest fix is
to pool replicates before peak calling and use the pooled BAM as
the signal.


CUDA out of memory at the start of training
-------------------------------------------

Symptom: ``torch.cuda.OutOfMemoryError`` in the first or second
training step.

The default training batch size (64) and input window (2114 bp) fit
comfortably on a 16 GB GPU at the default 9-layer, 128-filter model.
If you hit OOM, the fastest fixes:

* Reduce ``fit_parameters.batch_size`` from 64 to 32 (or 16).
* Use bf16 autocast: set ``fit_parameters.dtype`` to ``"bfloat16"``.
* Shrink the model: ``fit_parameters.n_filters`` from 128 to 64 or 48.
* Train on several GPUs: ``fit_parameters.batch_size`` is the global
  batch, so with ``fit_parameters.devices`` set to 2 each GPU holds
  half of it.

GPU memory at training time is dominated by activations
(``batch_size × in_window × n_filters × n_layers`` plus the
``expansion``-wide MLP activations) and the optimizer state. Reducing
``batch_size`` is the cheapest way to fit; reducing ``n_filters`` is
the cheapest way to keep batch size high.


Errors when training on several GPUs
------------------------------------

With ``devices`` greater than 1, training runs with DDP (see
:ref:`training on several devices <cli-several-devices>`). The errors
specific to it:

* ``ValueError: batch_size (64) must be divisible by the number of
  devices (3)`` — ``batch_size`` is the global batch and each GPU takes
  an equal share. Pick a ``batch_size`` that the number of devices
  divides.
* ``MisconfigurationException: `Trainer(strategy='ddp')` is not
  compatible with an interactive environment`` — multi-GPU training
  was started from a Jupyter notebook. Run it as a script or with
  ``cherimoya fit`` instead.
* ``ValueError: You set `devices=4` in Lightning, but the number of
  tasks per node configured in SLURM `--ntasks-per-node=1` does not
  match`` — under a SLURM batch job, Lightning expects SLURM to start
  one process per GPU. Request ``--ntasks-per-node`` equal to
  ``devices`` and launch with ``srun``.
* ``ValueError: The training set has N examples, fewer than one batch
  of B`` — raised on one device as well; no training step could be
  taken. Lower ``batch_size`` or add peaks.

GPUs are taken in order from those visible to the process, so
``devices: 2`` on a shared machine uses the first two unless
``CUDA_VISIBLE_DEVICES`` says otherwise.


CUDA out of memory in the attribute step
----------------------------------------

Symptom: ``torch.cuda.OutOfMemoryError`` from ``cherimoya attribute``
or from step 2 of ``cherimoya pipeline``.

Under DeepLIFT/SHAP, the default algorithm, ``batch_size`` counts
sequence-reference pairs, and each pair is run forward and backward
with its activations kept. On the default 9-layer, 128-filter model at
2114 bp, 16 pairs peaked at 4.0 GB, 32 at 7.8 GB, 64 (the default) at
15.5 GB and 512 at 124 GB, with about the same wall time at each, so
memory grows with ``batch_size``. Lower
``attribute_parameters.batch_size`` (64 → 32 → 16). With a fixed
``random_state`` the attributions are the same at any batch size, up
to float rounding.


"Convergence deltas too high" during attribution
------------------------------------------------

Symptom: ``RuntimeWarning: Convergence deltas too high: tensor([...])``
from ``cherimoya attribute`` or from ``deep_lift_shap`` in Python.

DeepLIFT/SHAP attributions for an example and a reference should sum
to the difference between the two predictions. The warning lists, for
each pair in a batch, how far they missed, and fires when any miss
exceeds ``warning_threshold`` (default 0.001). The threshold is
absolute, in the units of the attributed output — log counts, or the
profile wrapper's scalar — so compare the reported deltas with the
size of the predictions before deciding what they mean.

The known cause is calling ``deep_lift_shap`` in Python without
``additional_nonlinear_ops=attribution_ops()``: ``FusedDilatedConvNorm``
needs a rule, and how far the attributions miss without it depends on
the model and the inputs (see :doc:`api/deep_lift_shap`). ``cherimoya
attribute`` always registers it.


The first iteration is very slow, then it speeds up
---------------------------------------------------

Symptom: the first training step takes tens of seconds; subsequent
steps are fast.

That is Triton autotune. The first call to each Triton kernel sweeps a
list of (block size, num_warps, num_stages) configurations to find the
best one, which takes wall time. Once autotune is done, the chosen
configuration is cached for the process lifetime. There is nothing
wrong; nothing to fix. The same is true on the first inference call
(the inference megakernel autotunes separately).

If you need to amortize this across runs you can pre-warm by running
one batch through the model before timing anything you care about.


Training loss is NaN
--------------------

Symptom: ``fit`` stops with ``Training diverged: the model predicts NaN
or infinite counts after epoch N``.

The most common causes, in order:

1. **Mismatched strand counts**. If your signals are stranded but you
   passed only one bigWig (or vice versa) the loaded ``y`` will have
   the wrong shape. Check that the number of signal files matches the
   grouping you intend.

   Also confirm that a stranded ``(+, -)`` pair is wrapped as a single
   inner list — e.g. ``signals=[["plus.bw", "minus.bw"]]`` — rather
   than passed flat. A flat two-element list is now interpreted as
   two *independent* unstranded tracks, which silently disables the
   ``(+, -)`` swap during reverse-complement augmentation.
2. **bf16 overflow in the count head**. If you use ``dtype="bfloat16"``
   and the per-locus counts are very large, the log-counts loss can
   overflow. Fall back to ``"float32"`` to confirm; if that fixes it,
   scale your signal down (``preprocessing_parameters.scale_factor``
   when generating bigWigs).
3. **Learning rates that are too high**. Lower ``muon_lr`` and
   ``adam_lr``. With ``resume``, delete ``{name}.resume.ckpt`` first,
   since a resumed run must keep the settings it started with.


Stranded predictions come from only one strand
----------------------------------------------

Symptom: a stranded ``(+, -)`` model (TF ChIP, PRO-cap, ...) produces
a reconstructed profile (via
:class:`cherimoya.wrappers.ExpectedCountsWrapper`) with nearly all of
its signal on one strand, even though the observed data has comparable
coverage on both strands offset by ~100-300 bp.

This was a profile-loss bug fixed in v0.2.0. The
loss previously normalized each strand of a group independently, which
left the relative magnitude between strands an unconstrained gauge; the
inference wrapper distributes a group's counts with a *joint* softmax
across both strands, exponentiating that arbitrary offset and collapsing
the signal onto one strand. The loss now normalizes each signal group's
channels jointly, so the strand balance is a trained quantity. Models
trained on an older release have the miscalibrated offset baked into
their weights and must be **retrained**. Unstranded ATAC/DNase models
are unaffected (the change is bit-identical for single-channel groups).
See the :doc:`CHANGELOG`.


Training Pearson is stuck near zero
-----------------------------------

Symptom: validation count Pearson hovers at 0 or below for many
epochs and never climbs.

Things to check, in order:

1. **You're passing the same signal as both training signal and
   validation signal.** If they differ (e.g. by replicate), the model
   is being asked to generalize across replicates, which is much
   harder than generalizing across chromosomes.
2. **Validation chromosomes contain no peaks.** Check the
   ``Validation Set Size`` value printed at startup. If it's zero or
   tiny, your ``validation_chroms`` don't intersect your peak file —
   common when your peaks are subset to a single chromosome.
3. **The signal really is uninformative.** Train on a known-good
   ChIP-seq target (e.g. CTCF in K562 from ENCODE) as a control. If
   that converges, the issue is upstream of Cherimoya.
4. **You silently dropped controls.** If your trained-with-controls
   model is being evaluated without ``X_ctl``, the count head sees
   garbage and Pearson collapses. The evaluation step JSON must list
   the same ``controls`` as the fit step.


Pipeline cannot find a file
---------------------------

Symptom: ``FileNotFoundError: Pipeline cannot start; the following
inputs are missing: ...`` from ``cherimoya pipeline``.

The pre-flight check inside ``pipeline`` validates that every local
path in ``sequences``, ``loci``, ``negatives``, ``signals``,
``controls``, ``motifs``, ``model`` and ``exclusion_lists`` exists before
any expensive work starts, at the top level of the JSON and in the
``*_parameters`` sections of the steps that will run. Remote paths
(``http://``, ``https://``, ``s3://``, ``gs://``) are skipped because
resolving them requires network access. If a path looks remote but
isn't (e.g. a relative URL fragment), the check won't catch it.

If the missing path is a file the pipeline is *supposed* to generate
later in the run (e.g. you specified ``loci`` pointing at the not-yet
called peak file), set the offending key to ``null`` instead and let
the pipeline produce it. In a section, a path that starts with ``name``,
``fit_parameters.name`` or the ``output_filename`` of the seqlet or
annotation step is taken for a file the pipeline makes and not checked.


The pipeline stops before the first step
----------------------------------------

Besides missing files, ``cherimoya pipeline`` stops at once for these:

* ``PyTorch finds no GPU``: ``device`` is ``"cuda"``, the default. Run on a
  machine with a GPU, or set ``device`` to ``"cpu"``.
* ``The pipeline runs ..., which is not installed``: a program that a step
  calls (``modisco``, ``macs3``, ``figwig`` or ``ttl``) is neither on the
  ``PATH`` nor next to Python.
* ``No locus of ... is on the chromosomes of ...``: set the key it names to
  chromosomes that your peaks are on. The defaults are hg38's.
* ``... has loci on ..., which ... does not have``: the peaks and the FASTA
  file name chromosomes differently (``1`` and ``chr1``), or are for different
  genomes.


MACS3 hangs or returns no peaks
-------------------------------

Symptom: ``cherimoya pipeline`` sits on step 0.1 for a long time, or
the resulting ``*_peaks.narrowPeak`` is empty.

* If the BAM is large and you don't already have peaks, MACS3 itself
  can take ~10 min on a typical ChIP-seq library. This is normal.
* If the BAM is small and the resulting peak file is empty, your
  ``callpeaks_q`` is too strict. Try 0.1 or 0.5 to see if any peaks
  emerge; if so, your library is just shallow.
* If the file format auto-detection picked wrong (e.g. ``BAM`` when
  it should have been ``BAMPE``), set
  ``preprocessing_parameters.callpeaks_format`` explicitly.


figwig bam2bw says "Could not open alignment file" for a remote URL
-------------------------------------------------------------------

Symptom: ``figwig bam2bw`` fails on an ``s3://`` or ``https://`` path.

Cherimoya streams BAM/SAM and FASTA inputs through ``figwig bam2bw`` /
``tangermeme.io``. Streaming requires the remote storage to support
range requests for the file type involved. Public HTTPS BAMs hosted
on ENCODE, S3-presigned URLs, and standard GCS objects all work. If
the remote path requires credentials, set them in your environment
(``AWS_*`` for S3, ``GOOGLE_APPLICATION_CREDENTIALS`` for GCS) before
running ``cherimoya pipeline``.


.. _torch_compile_cudagraph_errors:

``torch.compile`` / CUDA-graph errors at inference time
-------------------------------------------------------

Symptom: an inference script raises a ``torch._dynamo`` /
``torch._inductor`` traceback originating from inside
``Cherimoya.forward``, or a CUDA-graph runtime error such as
``accessing tensor output of CUDAGraphs that has been overwritten
by a subsequent run``.

:class:`cherimoya.Cherimoya` wraps its forward in
``torch.compile(mode='max-autotune')`` by default, which captures a
CUDA graph and reuses preallocated buffer slots across calls. This
is fast but can interact unhappily with caller code that holds
references across calls, mixes graph and non-graph allocators, or
hits an inductor edge case for a specific PyTorch version.

If you hit any such error, two opt-outs are available, both
numerically equivalent to the default:

.. code-block:: python

   from cherimoya import Cherimoya

   # Full bypass: eager forward, no torch.compile at all.
   model = Cherimoya.load("checkpoint.torch", device="cuda",
                          compile=False)

   # Targeted: keep autotuned kernels, skip the CUDA-graph capture.
   model = Cherimoya.load("checkpoint.torch", device="cuda",
                          compile_mode='max-autotune-no-cudagraphs')

``compile_mode`` is forwarded directly to ``torch.compile(mode=...)``,
so any mode PyTorch accepts works (``'reduce-overhead'``,
``'default'``, etc.). When ``compile=False`` the mode is ignored.
Both opt-outs still go through Cherimoya's Triton inference kernels;
only the ``torch.compile`` wrapping changes. The test suite verifies
parity at ``atol=rtol=1e-4`` between ``compile=True`` and
``compile=False``.

The performance cost is the compile speedup itself: typically
~10-20% on the inference megakernel on recent GPUs, smaller on
training. **If you don't immediately recognize a** ``torch.compile``
**or CUDA-graph error, the safest fix is** ``compile=False`` — it
sidesteps the entire class of compile/cudagraph foot-guns at the
cost of that speedup.

From the CLI the same two settings are the ``compile`` and
``compile_mode`` JSON keys, accepted by ``evaluate``, ``attribute``,
``marginalize`` and at the top level of a ``pipeline`` JSON, where one
value reaches every step that loads a model — except ``attribute``,
which defaults to ``compile: false`` and never compiles under
DeepLIFT/SHAP::

    {"compile": false}
    {"compile_mode": "max-autotune-no-cudagraphs"}

.. note::

   For the megakernel to hit its fast path (precomputed bf16 weight
   cast reused across calls), call ``model.eval()`` before inference.
   Without ``.eval()`` the megakernel still runs correctly, but it
   recomputes the cast on every call — adding ~9-24% latency at small
   batch sizes and ~1-2% at production batch sizes. See
   :doc:`benchmarks` for the breakdown.


``Cherimoya.load`` rejects a checkpoint
---------------------------------------

Symptom: ``Cherimoya.load("...torch")`` raises ``KeyError: 'config'``
or ``UnpicklingError: Weights only load failed``.

The checkpoint was saved with the legacy ``torch.save(model, ...)``
pickle path that pre-dates v0.1.0 and is not loadable through the
current config-plus-state-dict loader. Retrain from scratch with the
current release.


Loaded model gives different predictions than training did
----------------------------------------------------------

Symptom: at the last training-epoch validation, count Pearson was X;
after ``Cherimoya.load`` it is materially different.

The saved checkpoint contains the **EMA-applied** weights, not the
running training weights. That is intentional and is what produces
the best validation numbers during training. There is no mismatch to
fix — the model you load is the correct one. Confirming:
:func:`cherimoya.training.fit` applies the EMA shadow before saving,
so the comparison should be against the *EMA* number printed in the
training log, not the mid-epoch training-loss number.
