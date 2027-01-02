Troubleshooting and FAQ
=======================

What can go wrong, by symptom. :doc:`glossary` defines the terms.


Is my dataset big enough?
-------------------------

As a rough guide, by the number of peaks:

* Fewer than 2,000: expect underfitting. Pool related experiments, or
  consider transfer learning.
* 2,000 to 10,000: workable, but watch the validation count Pearson, and try
  ``n_filters`` of 48 to 64.
* 10,000 or more: the defaults are appropriate.
* 50,000 or more: larger models (``n_filters`` of 192 or 256) become worth
  trying.

And by the depth of the library, in reads per peak:

* Fewer than 50: the profile loss is mostly noise. ``count_pearson`` can still
  mean something, but the measures of the profile's shape will be poor.
* Hundreds: the usual case.
* Thousands: typical of ATAC-seq and DNase-seq.

For a shallow library, pool the replicates.


The pipeline stops before the first step
----------------------------------------

``cherimoya pipeline`` checks its inputs before any expensive work.

* ``PyTorch finds no GPU``: ``device`` is ``"cuda"``, the default. Run on a
  machine with a GPU, or set ``device`` to ``"cpu"``.
* ``The pipeline runs ..., which is not installed``: a program that a step
  calls (``modisco``, ``macs3``, ``figwig`` or ``ttl``) is neither on the
  ``PATH`` nor next to Python.
* ``No locus of ... is on the chromosomes of ...``: set the key it names to
  chromosomes that your peaks are on. The defaults are for the human genome;
  see :ref:`other genomes <non-hg38>`.
* ``... has loci on ..., which ... does not have``: the peaks and the FASTA
  file name chromosomes differently (``1`` and ``chr1``), or are for different
  genomes.
* ```loci` is null, so MACS3 would call the peaks``: MACS3 reads only local
  files of reads. Give the peaks as ``loci`` when the signals are bigWigs,
  figwig files or URLs.


Pipeline cannot find a file
---------------------------

Symptom: ``FileNotFoundError: Pipeline cannot start; the following inputs are
missing: ...``

The message lists every local path that does not exist, at the top level of the
JSON and in the sections of the steps that will run. For a file that the
pipeline is supposed to make, such as peaks that have not been called yet, set
the key to ``null`` rather than to the name the file will have. A path in a
section that starts with ``name``, ``fit_parameters.name`` or the
``output_filename`` of the seqlet or annotation step is not checked, since it is
taken for a file that the pipeline makes.

The message also lists URLs for files that have to be local, which are the FASTA
file, the motifs, the model, bigWigs, figwig files and fragment files. Download
them first. Whether the other URLs exist is not checked.


MACS3 hangs or returns no peaks
-------------------------------

* MACS3 is slow on a large BAM. If you have peaks already, give them as
  ``loci``.
* If the peak file is empty, raise ``callpeaks_q`` to 0.1 or 0.5. If peaks then
  appear, the library is shallow.
* If MACS3 cannot read the file, set
  ``preprocessing_parameters.callpeaks_format``. For a paired-end BAM it is
  ``BAMPE``, which ``paired_end`` sets, and ``fragments`` is only for fragment
  files.


figwig bam2bw says "Could not open alignment file" for a remote URL
-------------------------------------------------------------------

``figwig bam2bw`` streams BAM files from ``http://``, ``https://``, ``s3://`` and
``gs://`` URLs, which needs a server that supports range requests. If the file
needs credentials, set them in the environment first (``AWS_*`` for S3,
``GCS_OAUTH_TOKEN`` for GCS). See :ref:`what can be remote <cli-conventions>`.


CUDA out of memory at the start of training
-------------------------------------------

The defaults fit on a GPU with 16 GB. Most of the memory is activations, which
scale with the batch size, the input window, ``n_filters`` and ``n_layers``. In
``fit_parameters``:

* Lower ``batch_size`` from 64 to 32 or 16.
* Set ``dtype`` to ``"bfloat16"``.
* Lower ``n_filters`` from 128 to 64 or 48.
* Set ``devices`` to 2, so that each GPU holds half of the batch.

A model with replaced layers or hooks in its blocks uses more, because it cannot
use the training function; see :doc:`adapting`.


CUDA out of memory in the attribute step
----------------------------------------

The fast path of DeepLIFT/SHAP chooses the size of its own steps and lowers it
when memory runs out. ``attribute_parameters.batch_size`` applies to the other
path, which small jobs, models the fast path does not take and
``"fast": false`` use. There it counts sequence-reference pairs. On the default
model at 2114 bp, 16 pairs peaked at 4.0 GB, 32 at 7.8 GB, 64 (the default) at
15.5 GB and 512 at 124 GB, with about the same time for the whole job, so lower
it. The attributions are the same at any batch size, up to rounding.


Errors when training on several GPUs
------------------------------------

See :ref:`training on several devices <cli-several-devices>` for how it works.

* ``ValueError: batch_size (64) must be divisible by the number of devices
  (3)``: ``batch_size`` is over all GPUs, and each takes an equal share.
* ``MisconfigurationException: `Trainer(strategy='ddp')` is not compatible with
  an interactive environment``: training on several GPUs was started from a
  Jupyter notebook. Use a script or ``cherimoya fit``.
* ``ValueError: You set `devices=4` in Lightning, but the number of tasks per
  node configured in SLURM `--ntasks-per-node=1` does not match``: request one
  task per GPU and launch with ``srun``.


The training set has fewer examples than one batch
--------------------------------------------------

Symptom: ``ValueError: The training set has N examples, fewer than one batch of
B``. Lower ``batch_size``, or check that the peaks are on the
``training_chroms``.


The first iteration is very slow, then it speeds up
---------------------------------------------------

The first call to a Triton kernel times several configurations and keeps the
fastest, and ``torch.compile`` compiles the model. Both happen once per process,
separately for training and prediction. Run one batch before timing anything.


Training loss is NaN
--------------------

Symptom: ``fit`` stops with ``Training diverged: the model predicts NaN or
infinite counts after epoch N``.

Check the signal and the controls for NaN, infinite or extreme values, and lower
``muon_lr`` and ``adam_lr``. With ``resume``, delete ``{name}.resume.ckpt``
before changing a setting, since a resumed run must keep those it started with.
If ``dtype`` is ``"float16"``, whose largest value is 65,504, try
``"bfloat16"`` or ``"float32"``, which hold far larger ones.


Training Pearson is stuck near zero
-----------------------------------

Symptom: the validation count Pearson stays around 0 for many epochs.

1. **The files do not belong together.** Check that the peaks, the signals and
   the FASTA file are for the same genome build and the same experiment.
2. **A stranded pair is not nested.** ``["plus.bw", "minus.bw"]`` is two
   unstranded groups, whose strands are not swapped when an example is reverse
   complemented. Write ``[["plus.bw", "minus.bw"]]``; see :doc:`multi_task`.
3. **There are few validation peaks.** The size of the validation set is
   printed at the start with ``verbose``. A Pearson over few peaks is noisy.
4. **The signal is uninformative.** Train on an experiment that is known to
   work, such as a CTCF ChIP-seq in K562 from ENCODE. If that converges, look
   at your data.

If only ``cherimoya evaluate`` gives a low Pearson, check that its ``controls``
are those of the training. Without them, a model that takes controls is given
zeros.


Stranded predictions come from only one strand
----------------------------------------------

Models of stranded signals that were trained with a version before 0.2.0 can put
nearly all of the predicted signal on one strand, because their loss did not
train the balance between the strands. Retrain them. Unstranded models are not
affected.


"Convergence deltas too high" during attribution
------------------------------------------------

Symptom: ``RuntimeWarning: Convergence deltas too high: tensor([...])``

The attributions for a sequence and a reference should sum to the difference
between their predictions. The warning lists how far each pair missed, and
appears when one misses by more than ``warning_threshold`` (0.001 by default).
The threshold is in the units of the output, so compare the deltas with the size
of the predictions before deciding what they mean.

Large deltas come from calling tangermeme's ``deep_lift_shap`` on a Cherimoya
model without ``additional_nonlinear_ops=attribution_ops()``. Use
:func:`cherimoya.deep_lift_shap.deep_lift_shap`, which registers those rules, as
does ``cherimoya attribute``. A model with a nonlinear layer of your own needs a
rule for it too; see :doc:`adapting`.


.. _torch_compile_cudagraph_errors:

``torch.compile`` / CUDA-graph errors at inference time
-------------------------------------------------------

Symptom: a ``torch._dynamo`` or ``torch._inductor`` traceback from inside
``Cherimoya.forward``, or a CUDA-graph error such as ``accessing tensor output of
CUDAGraphs that has been overwritten by a subsequent run``.

A model runs through ``torch.compile(mode='max-autotune')`` by default, which
records CUDA graphs that reuse the memory of their outputs from call to call.
Code that keeps an output across calls, or a bug in a version of PyTorch, can
then fail. Load the model without it:

.. code-block:: python

   from cherimoya import Cherimoya

   # No torch.compile at all.
   model = Cherimoya.load("checkpoint.torch", device="cuda",
                          compile=False)

   # Compiled with the same autotuning, but without CUDA graphs.
   model = Cherimoya.load("checkpoint.torch", device="cuda",
                          compile_mode='max-autotune-no-cudagraphs')

If you do not recognize the error, use ``compile=False``. The model still runs
through Cherimoya's own kernels, and its predictions are the same up to rounding.
``compile_mode`` takes any mode of ``torch.compile``.

The commands have the same two settings, ``compile`` and ``compile_mode``. At the
top level of a ``pipeline`` JSON they reach every step except ``attribute``,
which has its own ``compile``, off by default.


``Cherimoya.load`` rejects a checkpoint
---------------------------------------

Symptom: ``Cherimoya.load("...torch")`` raises ``KeyError: 'config'``
or ``UnpicklingError: Weights only load failed``.

``{name}.resume.ckpt`` is not a model, and gives the first error. Load
``{name}.torch``, or run ``fit`` again to finish the training (see
:ref:`resuming-a-fit`). Any other such file was written with
``torch.save(model, ...)`` by a version before 0.1.0, which cannot be loaded.
Retrain the model.


Loaded model gives different predictions than training did
----------------------------------------------------------

Symptom: the count Pearson of a loaded model is not that of the last epoch in the
log.

``{name}.torch`` is from the epoch with the best validation count Pearson, the
last one that the ``Saved?`` column of the log marks, and not from the last
epoch, which is ``{name}.final.torch``. The measures of the log are those of the saved EMA
weights, so the row of that epoch is the one to compare with.
