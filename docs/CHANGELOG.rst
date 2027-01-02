Changelog
=========

Unreleased
----------

Documentation
~~~~~~~~~~~~~

* The DNase-seq recipe and the bundled skill now recommend
  ``-ps 0 -ns 1``, replacing ``+1 / 0``, which had the strands swapped.
  The CLI tutorial's ATAC command no longer passes ``-f`` with ``-pe``.
* :ref:`What a seed fixes <reproducibility>` now describes how to repeat a
  training run on a GPU, with ``"compile_mode": "default"``.

Attribution
~~~~~~~~~~~

* :func:`cherimoya.saturation_mutagenesis.saturation_mutagenesis` predicts
  every single-base substitution of each sequence, for the log-counts, the
  profile or its negative entropy. It has a fast path that runs the model
  once per sequence and computes only what each edit changes, about 3 times
  faster on an H200 than running a trained 128-filter model on every edited
  sequence in float32. By default both paths are timed and compared on the
  first sequence, and the faster one is used. The fast path is an
  approximation. On 18 trained models, the relative L2 distance of its
  effects from float64's was lower than that of the model's own in float32,
  float16 or bfloat16.
  ``fast=False`` gives the result of tangermeme's
  ``saturation_mutagenesis``, which ``cherimoya attribute`` still calls.
* :func:`cherimoya.pisa.pisa` computes PISA attributions of a Cherimoya
  model's profile logits for one channel: for every output position, the
  DeepLIFT/SHAP attributions of the logit there to every input
  nucleotide. It registers Cherimoya's DeepLIFT rule and feeds zero
  control tracks, which a call to tangermeme's ``pisa`` needed a
  hand-written wrapper for. For float32 models it takes a fast path by
  default, 60 to 93 times faster than tangermeme's ``pisa`` on an H200
  with 64 to 256 filters, built like the log-counts' fast path of
  :func:`cherimoya.deep_lift_shap.deep_lift_shap`. It runs each output
  position's backward only over the positions that output depends on,
  and on a GPU runs the blocks in Triton kernels whose tile sizes come
  from the GPU's shared memory, falling back to PyTorch where they do not
  fit. Its attributions differ from tangermeme's by floating-point
  rounding; ``fast=False`` gives tangermeme's.
* :func:`cherimoya.deep_lift_shap.deep_lift_shap` takes its fast path for
  the profile too, ``output="profile"``, which attributes
  :class:`cherimoya.ProfileWrapper`'s objective as before, 6.6 times
  faster than tangermeme's ``deep_lift_shap`` on an RTX 3080 with 64
  filters. Its attributions differ from tangermeme's by floating-point
  rounding; ``fast=False`` gives tangermeme's. Thanks @adamyhe!
* ``output="negative_entropy"``, in
  :func:`cherimoya.deep_lift_shap.deep_lift_shap` and ``cherimoya
  attribute``, attributes the negative entropy of the predicted profile,
  ``sum(p * log(p))`` of its softmax, through the new
  :class:`cherimoya.NegativeEntropyWrapper`, on either path. Its
  log-softmax takes the DeepLIFT rule tangermeme 1.7.0 added for
  ``torch.nn.LogSoftmax``, so the ``tangermeme`` requirement is now 1.7.0. Thanks @adamyhe!
* With PyTorch older than 2.13, the fast paths of
  :func:`cherimoya.deep_lift_shap.deep_lift_shap` and
  :func:`cherimoya.pisa.pisa` keep working on a GPU after 8 combinations
  of model size and sequence length in one process. Every later one
  reached PyTorch's recompile limit, so the call warned and used
  tangermeme's slower path.
* :func:`cherimoya.deep_lift_shap.deep_lift_shap` works on a GPU that is not
  the current one, where it raised ``ValueError``, and inside
  ``torch.inference_mode()`` or with a model made there, where it raised
  ``RuntimeError``. Under ``torch.autocast``, and for a model with hooks, it
  uses tangermeme's function. Under autocast the fast path could run and then
  fail its check, and a model's hooks were not called.
* The fast paths of :func:`cherimoya.deep_lift_shap.deep_lift_shap` and
  :func:`cherimoya.pisa.pisa` are compared with tangermeme's as soon as the
  first sequences are done, and stop there if the two disagree. They
  attributed every sequence before the comparison.
* Without ``hypothetical``, both multiply the attributions by the input in
  place, unless the product has a wider dtype than they do. A second copy of the result was
  held, 34 GB for the PISA attributions of 1,000 sequences of 2,114 bp.
* The attribution functions, ``saturation_mutagenesis`` and
  ``variant_effect`` raise a ``TypeError`` that says to pass the model itself
  when they are given a wrapped one, and take numpy integers for ``group``
  and ``channel``.

Variant effects
~~~~~~~~~~~~~~~

* :func:`cherimoya.variant_effect.variant_effect` scores the substitutions,
  insertions and deletions of a VCF or a DataFrame by how much they change
  the predicted log-counts. An insertion or deletion keeps both flanks, so
  the two sequences differ in length. For at least 12,288 variants on a GPU
  it can take a fast path, in which nearby variants share the activations of
  the reference: 453,748 variants of chromosome 22 took about 3.5 seconds on an
  H200 with a trained 128-filter model, about 6 times faster than its exact
  path. The fast path is an approximation. Its relative L2 distance from the
  exact path's effects had a median of 0.10 and a maximum of 0.19 over 164
  trained models. Each call
  measures it on 1,024 variants and falls back to the exact path, with a
  warning, when it is above 0.25. ``fast=False`` always takes the exact path,
  whose Triton kernels predict sequences of different lengths in one batch.
  When the GPU runs out of memory, the fast path halves its batches, up to
  four times, before it falls back.
  ``in_window`` must be longer than twice the model's trimming.

Training
~~~~~~~~

* :func:`cherimoya.training.fit` and ``cherimoya fit`` take ``resume``
  (``fit_parameters.resume`` in a ``pipeline`` JSON; default false),
  which rewrites ``{name}.resume.ckpt`` after every epoch and removes it
  when the run finishes. The file holds the live and EMA weights, the
  optimizer and learning-rate schedule state, the counters, the best
  validation score and the logs, and when it exists ``fit`` continues
  from it, so a run on a node that died is continued by running the same
  command again. Before, a crash restarted the run from epoch 0, because
  the checkpoints hold only the EMA weights (#53). The default writes the
  same files as before, and ``Cherimoya.load`` does not read the resume
  file.
* ``cherimoya fit`` holds less host memory, which grows with the number
  of signal tracks: with 1,024 bigWigs, 1,000 training peaks, 2,000
  negatives and 600 validation and 600 test loci its peak fell from
  40.1 GB to 31.1 GB. ``PeakGenerator`` dropped the count outliers by
  boolean indexing, which held a second copy of the peak signals while
  the first was alive; it now moves the kept rows forward in place. The
  evaluation after training ran while the training dataset and the
  validation tensors were still alive, so its own arrays stacked on
  them; ``fit`` now releases them first, along with the validation
  negatives it kept after joining them to the peaks. The training
  examples and their order are unchanged.
* :func:`cherimoya.training.fit` with ``num_workers`` of 1, the default,
  makes the training batches in a thread rather than in another process,
  which had to pass each batch back. It uses up to four CPU threads. With
  256 signal tracks, the steps of a bfloat16 fit on an H200 took 11 to 15 ms
  rather than 21 to 25, and 9.5 rather than 15.5 with the signals in
  ``uint16``. With 1 or 64 tracks they take the same time as before. The examples and their order are the same. A
  dataset other than :class:`cherimoya.io.PeakNegativeSampler` itself still
  gets a process.
* With ``devices`` above 1, the ranks other than 0 release their copy
  of the training and validation tensors when training ends. They
  returned before the release above, and their processes stay alive
  while rank 0 evaluates, so each held its full copy through rank 0's
  evaluation: 21.1 GB for rank 1 with 1,024 bigWigs and 2 devices, now
  2.6 GB.
* Validation takes its measures one batch at a time and keeps only what
  each row contributes, rather than the logits of the whole validation
  set, and ``cherimoya evaluate`` predicts and scores the loci a whole
  number of batches at a time, taking the profile measures over slices
  of at most 256 MB of logits. Neither holds a copy of the predicted
  profiles as large as the observed signal any longer. The values they
  report are unchanged, bit for bit. With 1,024 bigWigs the peak host
  memory of a ``cherimoya fit`` run went from 31.2 to 23.7 GB, and with
  256 bigWigs and 3,600 test peaks from 17.0 to 7.4 GB.
* Validation takes each batch's measures over slices of at most 64 MB
  of logits, rather than over the whole batch. When training on a CPU, with
  1,024 bigWigs and batches of 64, the rise in host memory while a batch
  is scored went from about 2.1 to 0.7 GB, and the values it reports are
  unchanged, bit for bit.
* Validation computes its measures on the device the model is on, rather
  than on the CPU. On an H200, a batch of 64 with 256 tracks takes 6.7 ms
  rather than 236, and one with 1,024 tracks 20 ms rather than 531. On a
  GPU, the validation count Pearson, which chooses the saved checkpoint,
  is unchanged for signals of whole numbers that sum to less than
  2\ :sup:`24` in each track of a locus. It can differ by floating-point
  rounding for other signals, such as normalized ones, as the count MSE
  can for every signal and the profile measures can with
  ``dtype="float32"``. With ``"bfloat16"`` or ``"float16"`` the profile
  measures are taken in float32, as the training loss is, so
  ``Validation MNLL`` and ``Validation Profile Pearson`` are not
  comparable with earlier logs.
* When any signal group has more than one channel, the loss scores all
  groups of one size together, rather than one group at a time, and no
  longer makes the CPU wait for the GPU at each step. On an H200, the loss
  and its backward for a batch of 64 take 0.32 ms rather than 1.29 with 8
  stranded pairs and 0.48 ms rather than 20.1 with 128. The values differ
  by floating-point rounding.
* When training on a GPU, a profile head that runs as a convolution, as
  it does above 13 output channels, covers only the positions the output
  reads, 1,074 of 2,114 by default. On an H200, the forward and backward
  of the default model at batch 64 in float32, compiled, take 9.9 ms
  rather than 11.0 with 16 tracks and 12.8 rather than 16.4 with 256.
  Training results differ by floating-point rounding. Evaluation mode,
  passes without gradients and the CPU still convolve every position, so
  the predictions and attributions of a model in evaluation mode do not
  change.
* ``signal_dtype`` and ``control_dtype``, in
  :func:`~cherimoya.io.PeakGenerator`, ``fit_parameters`` and the
  ``cherimoya evaluate`` JSON, set the dtype the signals and controls are
  read into and held in, float32 for every signal before. The default for
  both, ``"auto"``, holds signals that all come from figwig files in the
  narrowest dtype that holds every value of their tracks, up to float32,
  and any others, bigWigs among them, in float32. The bigWigs are read straight into the
  dtype, batches reach the device in it, and each batch, or slice of the
  validation set, becomes float32 where it is used. With 1,024 bigWigs,
  1,000 training peaks, 2,000 negatives and 600 validation and 600 test
  loci, the peak host memory of ``cherimoya fit`` on a CPU went from 22.1
  GB to 11.9 GB with ``"uint16"`` and 6.9 GB with ``"uint8"``, and the
  model, logs and performance files were identical to float32's. Values
  the dtype cannot hold are capped or rounded, with a warning.
  :func:`~cherimoya.training.fit` and
  :func:`~cherimoya.performance.calculate_performance_measures` take
  signals of any dtype. The ``tangermeme`` requirement is now 1.8.0,
  whose ``extract_loci`` reads into a given dtype.
* ``signals`` and ``controls`` take figwig files, in
  :func:`~cherimoya.io.PeakGenerator`, ``cherimoya fit``, ``cherimoya
  evaluate`` and ``cherimoya pipeline``, alone or mixed with bigWigs. A
  file's path gives every track in it, pairing the strands it records,
  and ``"<file>#<track>"`` gives one track. A file with more than one
  track raised a ``ValueError`` before, since each path was counted as one
  channel. The ``figwig`` requirement is now 0.4.0. ``cherimoya
  pipeline`` checks that each named track is in its file before it starts.

* A model that was made inside ``torch.inference_mode()`` and then moved to
  another device, or converted to another dtype, outside of it works like
  any other. Switching it to evaluation mode raised ``RuntimeError:
  Inference tensors do not track version counter``.
* Predictions and training steps on a GPU work for batches with more than
  2\ :sup:`31` values per tensor, the number of sequences times the
  length times the number of filters: more than 7,936 sequences of 2,114
  bp with 128 filters. The hidden layer of a training step is wider, so
  training reached the limit at smaller batches. The kernels computed
  positions in 32 bits, which wrapped to addresses before the tensor.
  That crashed with an illegal memory access or, where PyTorch already
  held that memory, overwrote other tensors without an error. Results and
  speed at smaller batches are unchanged.
* Repeated GPU passes over the same input in one process now give the same
  bits. The training kernels added each chunk's normalization statistics
  with atomic adds, in whatever order the chunks finished, so the mean
  could change in its last bit, and TF32 could turn that into a change of
  about 1e-5 in a linear layer's gradient. Each chunk now stores its sum
  and the sums are added in a fixed order. This costs the forward pass
  about 3.5% of its throughput, the median over 12 trained models at three
  precisions on an H200. Runs in
  separate processes can still differ; see :ref:`what a seed fixes
  <reproducibility>`.
* Training steps are 3% to 9% faster with 128 and 256 filters on an H200
  with ``compile`` on, from new Triton kernels for the fused convolution
  and normalization. The forward and backward of that operation alone take
  8% to 25% less time and allocate 32% to 47% less memory; the peak memory
  of a step is unchanged. They run for float32, bfloat16 and float16
  inputs when the number of filters is a multiple of 8 from 40 to 256 and
  that number times the length is a multiple of 16, except under Triton
  3.8, and return the same bits as the previous kernels do at the same
  ``num_warps``, checked with Triton 3.5, 3.6, 3.7 and 3.9. The previous
  kernels chose ``num_warps`` by timing, so two processes could round
  differently; the new ones fix it. An H200 runs an extra kernel at large
  dilations, with the same bits.
* Training on a GPU takes about a quarter to a third less time per step
  and about a quarter of the memory. For the default model on an H200, at
  a batch size of 64 with ``compile_mode="default"``, a forward and
  backward went from 12.8 ms to 8.7 ms in float32 and from 7.5 ms to 4.9
  ms in bfloat16, and its peak memory from 3.9 GB to 1.1 GB and from 2.0
  GB to 0.6 GB. In training mode each block now runs as one function that
  keeps only its input for the backward, and the stem and the profile head
  run as matrix products when there are at most 13 output channels.
  Gradients differ from the previous ones by floating-point rounding.
  Blocks with hooks, replaced submodules, more than 256 filters or fewer
  than 16 run as before, as does evaluation mode, so existing models'
  predictions and attributions do not change.
* A second derivative through a Cheri Block on a GPU now raises an error,
  in training and in evaluation mode. It was inaccurate before, without a
  warning, because the backward of the fused convolution and
  normalization is not itself differentiable. The CPU path gives correct
  second derivatives.
* On a GPU, ``cherimoya fit`` orthogonalizes the projection matrices of
  one shape together in its Muon step, rather than one at a time. A step
  of the default model at a batch size of 64 on an H200 went from 10.5 to
  8.9 ms in float32 and from 6.9 to 5.3 ms in bfloat16, with
  ``compile_mode="default"``. The weights after 40 steps had the same bits
  as before on an H200; other GPUs could round differently. Checkpoints of
  either version resume in the other, and training on a CPU gives the same
  bits as before.
* Fits on a GPU no longer stop with ``operation failed due to a previous
  error during capture``. Every validation recorded new CUDA graphs, because
  the weights that the inference kernels read moved in memory, and a
  recording failed if Python's garbage collector freed a compiled kernel
  during it. These weights now keep their place between epochs, and the
  collector does not run during a compiled forward or its backward.
* ``fit`` raises an error when the model predicts NaN or infinite counts
  after an epoch. A NaN correlation counted as 0, so without negatives in
  the validation set a run that diverged in its first epoch saved NaN
  weights as the best model and trained to the end. It also raises when the validation signal has NaN or infinite values, and
  warns when the validation set has fewer than three peaks, for which the
  correlation that chooses the checkpoint is not meaningful.
* A ``fit``, or a ``pipeline`` on one device, stopped by SIGTERM while
  training exits with code 143 and says so. When the main process alone
  received the signal it exited with 0 and no message, so workflow managers
  took the run as finished.
* ``fit`` with ``resume=True`` and one epoch finishes. It raised
  ``FileNotFoundError`` after training, before the CLI's evaluation.
* A model fit with ``loss_weights`` can be fit again without them, and a
  model whose ``lw0`` does not require a gradient can be fit, with both
  ``lw0`` and ``lw1`` fixed. Both raised ``AttributeError`` in the first
  training step.
* ``fit`` creates the folder of the model's name when it does not exist,
  rather than failing after the first epoch.

Prediction
~~~~~~~~~~

* Predictions on a GPU under ``torch.no_grad()`` are faster. For the
  default model on an H200 with ``compile_mode="default"``, a batch of 64
  went from 2.65 to 1.37 ms in float32 and from 1.90 to 1.16 ms in
  bfloat16, and a batch of 512 from 17.8 to 9.4 ms and from 12.9 to 7.7
  ms. Peak memory in float32 fell from 232 to 166 MiB at a batch of 64;
  in bfloat16 it is about the same. The stem and its GELU are one kernel,
  the profile head is a matrix product over the positions the model
  returns when there are at most 13 output channels, the last block
  computes only the rows the heads read, and each block makes two passes
  over the GPU rather than three. Above 128 filters, the blocks add the
  MLP's output to the residual rather than holding both. An H200 skips
  the autotuning of the blocks' kernels, which took most of the first
  call.
* Predictions on a CPU without gradients are faster in float32. At a batch
  size of 64 and 2,114 bp, the default model took 5.0 ms per sequence with 16
  threads, where it took 10.0 compiled and 20.9 with ``compile=False``, and
  15.9 ms with 4 threads, where it took 27.2 and 39.9. They no longer wait
  for ``torch.compile``, which took about 5 seconds. The blocks run on a few
  sequences at a time and reuse their buffers; new ones came from the
  operating system for every operation. Predictions change by floating-point
  rounding, and models with hooks on their layers or replaced layers run as
  before.
* The predictions of existing models change by floating-point rounding.
  Over 50 trained models in float32, the error against float64 is 1.00
  times the previous one in the median for the profile logits and 1.01
  times for the log-counts, and at most 1.14 and 1.59 times. Under
  bfloat16 autocast the medians are 0.79 and 1.00 times, and the largest
  ratios 1.21 and 1.20.
* The ``state_dict`` of a model with bfloat16 weights has the same keys in
  evaluation mode as in training mode. Each block added ``_w1_eval_bf16``.
* A copy of a compiled model, from ``copy.deepcopy``, runs its own weights.
  It ran the original's, so editing the weights of the copy did not change
  its predictions, with the default of ``compile=True``. In evaluation mode
  on a GPU, a copied block could also use the original's cached weights after
  as many in-place edits as the original had seen, compiled or not.
* A model whose ``blocks`` are not :class:`cherimoya.CheriBlock`, as
  :doc:`architecture` describes, runs in evaluation mode. It raised
  ``AttributeError``, also in the first validation of ``fit``. A
  ``CheriBlock`` inside another module uses its current weights after an
  in-place edit, as those directly in ``blocks`` do.

Command line
~~~~~~~~~~~~

* ``cherimoya detect-shift`` measures the read shift a BAM or fragment
  file already carries and prints it as JSON: the symmetry axes of the
  base profile around plus-strand starts and minus-strand ends, and the
  strand offset, whose negative is ``pos_shift + neg_shift``. ``--assay
  atac`` names the shift ``none``, ``+4/-4`` or ``+4/-5``; ``--assay
  dnase`` names it ``none`` or ``0/+1``. ``pysam`` is now a direct
  dependency.
* ``cherimoya pipeline`` samples its negatives with ``random_state``, and
  ``cherimoya negatives`` takes ``--random_state``, 0 by default. The sample
  was not seeded, so two runs of one JSON trained on different negatives, and
  ``fit_parameters.resume`` refused to continue when their number changed.
* The negatives of a pipeline with several peak files are matched to the
  peaks of all of them, and avoid them. Only the first file was used.
* A ``*_parameters`` section of a pipeline JSON may hold only the keys to
  change. The others take the values that ``cherimoya pipeline-json`` writes.
  They could take the pipeline's instead, such as a fit batch size of 512
  rather than 64. A key that has a value there, such as ``n_filters``, is
  therefore not read from the top level of the JSON. Leaving out ``chroms``
  or ``loci`` raised ``KeyError`` after training.
* ``null`` in a section of a pipeline JSON is passed on for ``test_chroms``,
  ``chroms``, ``min_total_steps``, ``num_threads``, ``group``, ``n_loci`` and
  ``warning_threshold``, where it is a setting. It was dropped, so
  ``"test_chroms": null`` still evaluated on hg38's test chromosomes.
* ``cherimoya pipeline`` raises an error for BAM or fragment files in several
  groups, which it merged into one track. A flat list of files is still
  merged.
* A pipeline whose ``name`` or folder has a space runs TF-MoDISco, which
  failed after training, and ``modisco_motifs_parameters.verbose`` can be
  false when the pipeline's is true.
* The files that a section of a pipeline JSON names reach the steps that read
  them. The seqlet step reads the ``ohe_filename``, ``attr_filename``,
  ``idx_filename`` and ``loci`` of ``attribute_parameters``, and the
  annotation step the ``output_filename`` of ``seqlet_parameters``, unless
  their own sections name others. The steps after the fit use the model that
  the ``name`` of ``fit_parameters`` gives. They read the files that the
  pipeline names by default, so such a run failed after training or
  attribution, used files left there by an earlier run, or gave the seqlets
  the coordinates of other loci when both lists had the same length.
* The commands that read a JSON warn about a key that no command reads, and
  name the closest one that is read. They raise an error for a number or a
  boolean in quotes, and take ``1e5`` for a whole number.
* ``cherimoya pipeline`` checks more before it runs anything: a GPU if
  ``device`` is one, the programs that its steps call, the windows, the
  chromosome splits, and that the peaks have loci on the chromosomes of the
  fit and attribution steps. It makes the folder in ``name`` if there is none.
  The input files named in the sections of the steps that will run must exist
  too, unless an earlier step makes them, rather than only those at the top
  level of the JSON.
* ``num_threads`` holds for ``cherimoya fit`` with ``devices`` above 1. Lightning
  replaced it with each process's share of the machine's cores.
* ``cherimoya pipeline``, ``fit`` and ``evaluate`` say that ``signals`` must be
  given when it is an empty list, and ``fit`` and ``evaluate`` when it is null.
* ``cherimoya seqlets`` prints the number of seqlets with ``verbose``, which it
  accepted and did not use.
* ``fit`` accepts a whole number, such as 1, for ``negative_ratio`` when
  ``verbose`` is set. It raised a ``ValueError`` after loading the data.
* ``fit``, ``evaluate``, ``attribute``, ``marginalize`` and ``negatives``
  name what is wrong with a BED file that they cannot use, and ``fit`` warns
  if a bigWig's chromosome lengths are not those of the FASTA file.
* A model raises a ``ValueError`` for a sequence no longer than what it trims,
  and ``evaluate`` for an ``out_window`` other than what the model predicts.
* ``cherimoya detect-shift`` exits with 2 when it cannot read its input. It
  exited with 1, which means ``inconclusive``.
* The bundled Claude Code skill is shorter and matches this version. Run
  ``cherimoya install-skill --force`` to replace an installed copy.


v0.3.1
------

Attribution
~~~~~~~~~~~

* :func:`cherimoya.deep_lift_shap.deep_lift_shap` computes DeepLIFT/SHAP
  attributions of a Cherimoya model with Cherimoya's DeepLIFT rule
  registered, and ``cherimoya attribute`` calls it. For the log-counts in
  float32 it takes a fast path by default, 7 to 8 times faster than
  tangermeme's ``deep_lift_shap`` on an H200. Its attributions differ
  from tangermeme's by floating-point rounding; ``fast=False``
  (``"fast": false`` in ``cherimoya attribute``) gives tangermeme's.
  cherimoya now requires ``tangermeme >= 1.6.0``. Thanks @emattei!

* The log-counts ``output`` of ``cherimoya attribute`` is
  ``"logcounts"`` rather than ``"counts"``, since
  :class:`cherimoya.LogCountWrapper` returns log-counts. ``"counts"``
  still works, with a ``FutureWarning``, and will be removed in
  cherimoya 0.7.0.

CLI and pipeline
~~~~~~~~~~~~~~~~

* The pipeline converts SAM/BAM and fragment files to bigWigs with
  ``figwig bam2bw``, which takes bam2bw's arguments and writes the same
  bigWig entries, and the dependency ``bam2bw>=0.4.1`` is replaced by
  ``figwig[bam2bw]>=0.1.0``. figwig's benchmarks convert a 2.4 GB
  ATAC-seq BAM in 4.65 s against bam2bw's 58.48 s at ``-p 2``.

* ``preprocessing_parameters.n_jobs``, 8 by default, is the number of
  cores the conversion runs on. It replaces the ``-p -1`` passed to
  bam2bw, which figwig would read as every CPU of the machine.

* ``fit_parameters.num_threads``, 4 by default, is the number of threads
  PyTorch uses for CPU operations in each process ``cherimoya fit`` runs.
  At PyTorch's default of one per physical core, a GPU fit's validation
  measures took 104 CPU s per epoch on a 256-CPU machine, against 0.43 at
  4 threads. Training on the CPU needs more than 4 threads; raise
  ``num_threads`` or set it to ``null``.

Documentation
~~~~~~~~~~~~~

* ``paired_end`` (``-pe``) was documented as changing how bam2bw
  reconstructs fragments. It only sets the MACS3 format to ``BAMPE``,
  and the converter never receives it.

v0.3.0
------

This release moves training onto PyTorch Lightning, with training on
several GPUs; evaluates every model on a held-out test set and reports
how well it separates peaks from negatives; makes DeepLIFT/SHAP the
default attribution, with correct rules for Cherimoya's layers; and
fixes bugs that silently gave wrong results in the CLI, the kernels and
the seqlet coordinates. It contains everything since v0.2.0: v0.2.1 was
versioned but never tagged or published, and its entries are included
here.

**Checkpoints are unchanged.** Every checkpoint from an earlier version
loads and computes the same outputs, and a checkpoint written by this
version loads in earlier ones. Training is not bitwise identical to
v0.2.0 with the same seed, because the peak jitter now covers its full
range (below).

Breaking changes
~~~~~~~~~~~~~~~~

* ``Cherimoya.fit`` is removed. Training moved to PyTorch Lightning, and
  the replacement is :func:`cherimoya.training.fit`, which builds a
  ``lightning.Trainer`` around the new
  :class:`cherimoya.training.CherimoyaModule` and returns the trainer
  rather than the best validation correlation (that is
  ``trainer.checkpoint_callback.best_model_score``). The signature
  differs: ``training_data`` is the dataset, a
  :class:`~cherimoya.io.PeakNegativeSampler`, rather than a
  ``DataLoader``, since the module builds the loader itself; the three
  optimizers and three schedulers are no longer passed in but built
  from ``muon_lr``/``muon_wd``, ``adam_lr``/``adam_wd``,
  ``lw_lr``/``lw_wd``/``lw_momentum`` and the schedule lengths
  ``n_warmup_steps`` / ``n_decay_steps``; ``device`` is replaced by
  Lightning's ``accelerator`` and ``devices``; and ``dtype`` must be one
  of the strings ``'float32'``, ``'bfloat16'`` or ``'float16'``.
  **Code that calls** ``model.fit(...)`` **fails with**
  ``AttributeError``. The :doc:`tutorials/python_api` shows the
  replacement call with the CLI's schedule.

* ``cherimoya batch`` is removed, along with its subparser, its CLI
  reference section and the "Batch mode" section of the pipeline
  tutorial. **A script that invokes it now fails with an argparse
  error.** The equivalent is to write the per-experiment pipeline JSONs
  and run ``cherimoya pipeline`` on each, which is what ``batch`` did
  internally. ``joblib``, which only ``batch`` imported, is dropped from
  the dependencies.

* **``cherimoya fit`` evaluates on a held-out test set as well as the
  validation set, and its output files are renamed.** The validation
  chromosomes choose the checkpoint and drive early stopping, so the
  single ``{name}.performance.tsv`` they produced was not an
  independent estimate. A new ``test_chroms`` key (default ``chr1``,
  ``chr3``, ``chr6``, which the default split already left out of
  training and validation) is evaluated after training too.
  ``{name}.performance.tsv`` becomes
  ``{name}.validation.performance.tsv``, ``{name}.evaluate.json``
  becomes ``{name}.validation.evaluate.json``, and the test run writes
  ``{name}.test.performance.tsv`` and ``{name}.test.evaluate.json``;
  ``test_chroms: null`` skips it. **Scripts that read**
  ``{name}.performance.tsv`` **must switch to one of the new names.**

* **``fit`` refuses to start when two of** ``training_chroms``,
  ``validation_chroms`` **and** ``test_chroms`` **share a chromosome.**
  A fit JSON written before ``test_chroms`` existed gets the default
  ``chr1``/``chr3``/``chr6``, so one whose custom split trains on any of
  them now raises ``ValueError`` naming the shared chromosomes; set
  ``test_chroms`` to held-out chromosomes, or to ``null``.

* **``cherimoya attribute`` computes DeepLIFT/SHAP by default**, the way
  bpnet-lite's attribute step does. A new ``algorithm`` key takes
  ``"deep_lift_shap"`` (the default) or ``"saturation_mutagenesis"``,
  the previous behaviour; both write ``(n, 4, attr_window)`` arrays to
  the same files, so ``cherimoya seqlets`` and TF-MoDISco read either.
  DeepLIFT/SHAP attributes the whole ``in_window`` against
  dinucleotide-shuffled references with
  :func:`cherimoya.deep_lift_shap.attribution_ops` registered, and saves
  the centred slice. Three keys configure it, with bpnet-lite's
  defaults: ``n_shuffles`` (20), ``warning_threshold`` (0.001) and
  ``random_state`` (0; in a pipeline JSON, ``null`` inherits the
  top-level seed). Its ``batch_size`` default is 64 rather than 512:
  each item is a sequence-reference pair run forward and backward, and
  on a 9-layer, 128-filter model at 2114 bp, 512 pairs peaked at 124 GB
  of GPU memory and 64 at 15.5 GB, with the same wall time. The step no
  longer compiles the model by default (``compile: false``): neither
  algorithm ran faster compiled, and compiling added 6-70 s to the
  first call; DeepLIFT/SHAP never compiles, since its backward hooks
  cause graph breaks and recompiles.

* A new attribute ``group`` key (default ``0``) selects which signal
  group of a multi-group model is attributed (#52). **For a multi-group
  model this changes the default target** from every group -- ISM
  averaged the count head's outputs and the profile target softmaxed all
  groups together -- to group 0. ``"group": null`` restores the old
  target under saturation mutagenesis. Single-group models are
  unaffected.

* **Training is seeded by default.** ``random_state`` defaults to ``0``
  in the fit and pipeline JSONs, and :class:`cherimoya.Cherimoya` takes
  a ``random_state`` that seeds its initialization from a local
  ``torch.Generator``. The seed previously reached only the sampler, so
  two runs with the same seed started from different weights.
  **Rerunning an unchanged fit JSON now rebuilds the same model; vary**
  ``random_state`` **to get replicates.** ``random_state: null`` no
  longer means "unseeded": ``fit`` draws a seed, prints it, and records
  it in the evaluate JSONs, so the run can be repeated. A JSON that
  omits the key is accepted.

* **Peak jitter now reaches** ``+max_jitter``. The window offset was
  drawn from ``randint(0, 2 * max_jitter)``, which excludes its upper
  bound, so shifts ran from ``-max_jitter`` to ``max_jitter - 1``.
  Including both ends changes the sampler's random stream: **the same
  seed now draws different batches than before.**

* **Early stopping is off by default** (``early_stopping: null``; it was
  ``5``), and **a minimum step count overrides** ``max_epochs``: the new
  ``min_total_steps`` key (default 20000) raises ``max_epochs`` until the
  run reaches that many optimizer steps, and lays the warmup and cosine
  decay out over the raised value. An epoch is one pass over the peaks,
  so 20 epochs was 280 steps for an experiment with 14 batches of peaks
  and 54,000 for one with 2,700, and a patience counter on the EMA
  validation metric was ending runs partway through the decay.
  ``min_total_steps: null`` disables the floor.

* **``{name}.log``'s training columns are averaged over the epoch's
  batches.** They held whatever the last full batch produced, a
  single-batch estimate noisy enough to look flat or non-monotonic while
  the model improved; expect new logs to sit at a different level and
  move more smoothly. Thanks to Ethan Armand for the report in issue
  #19. The log also gains four columns before ``Saved?``, which stays
  last (see Evaluation).

* Keys removed because nothing read them, or because ``fit`` always
  overwrote them: the fit ``performance_filename``, the seqlets
  ``exclusion_lists`` and ``in_window``, ``attribute_parameters.out_window``
  and the pipeline's ``fit_parameters.count_loss_weight``. A JSON that
  still sets one is accepted and the key ignored.
  ``marginalize_parameters.output_folder`` is renamed to
  ``output_filename``, the key ``cherimoya marginalize`` reads.

* ``cherimoya pipeline-json`` requires ``-s``, ``-i``, ``-n`` and
  ``-o``, and ``cherimoya negatives`` requires ``-f``; omitting one used
  to produce a JSON of nulls or fail later with ``TypeError``.

Training
~~~~~~~~

* **Training can run on several GPUs.** ``devices`` is a new parameter
  of :func:`cherimoya.training.fit` and of the fit and pipeline JSONs,
  ``1`` by default; ``-1`` uses every visible device. More than one
  device trains with DDP. ``batch_size`` is the global batch, split
  evenly across the devices, and the new
  :class:`cherimoya.io.ShardedEpochSampler` gives each device a
  contiguous slice of every global batch, so each step sees exactly the
  examples one device would. Validation is split across the devices
  without padding and its metrics are computed over the whole set. With
  fixed ``loss_weights``, the read depths the profile loss is divided by
  are those of the global batch. Lightning starts every rank after the
  first by re-running the command, so ``cherimoya fit`` prints and
  evaluates on rank 0 only, and every rank uses rank 0's seed; under
  ``srun``, which starts every rank at once, each derives the same seed
  from ``SLURM_JOB_ID`` and ``SLURM_STEP_ID``. In ``cherimoya pipeline``,
  a ``devices`` other than 1 runs the fit step as its own ``python -m
  cherimoya_cli fit`` process. Training on several devices sets
  ``torch._dynamo.config.optimize_ddp = False``, because the DDP graph
  splitting it controls hung under the model's CUDA-graph compile mode.

* **The Kendall loss weights can be replaced by constants.** A
  ``loss_weights`` tuple, in :func:`~cherimoya.training.fit` and the fit
  and pipeline JSONs, replaces the learned ``lw0`` / ``lw1``, and the
  profile loss is then divided by each signal group's own batch-mean
  read depth, since the MNLL scales with depth and ``lw0``/``lw1`` hold
  one weight per group. ``(1.333, 0.274)`` reproduces the operating
  point the learned weights reach: +0.0001 median count Pearson over 44
  accessibility experiments (95% CI [-0.0012, +0.0011]), within 0.005 on
  two TF panels of 22 and 26, and on 24 four-experiment multi-task
  models +0.0021 per group over a pooled divisor (68 of 92 groups) and
  +0.0014 over the learned weights (59 of 92). ``verbose`` reports which
  scheme is in force.

* ``dtype='float16'`` scales the loss, through Lightning's
  ``16-mixed``; the previous loop ran fp16 under autocast with none.
  ``verbose`` prints the per-epoch table above Lightning's progress bar,
  and a ``progress_bar`` key (default ``null``) draws the bar only when
  stdout is a terminal or a Jupyter kernel. ``compile`` and
  ``compile_mode`` in a fit JSON apply to the training model and the
  evaluations.

* :func:`~cherimoya.training.fit` raises ``ValueError`` for a training
  set smaller than one global batch, an empty validation set, or one
  with fewer examples than devices, rather than training on nothing or
  failing with an unrelated error. An unseeded sampler on several
  devices gets rank 0's seed, rather than each rank taking its slice of
  a different epoch.

* :class:`~cherimoya.io.PeakNegativeSampler` rejects ``negative_ratio >
  0`` with an empty negative set at construction, rather than raising
  ``IndexError`` partway into the first epoch, and
  :func:`~cherimoya.io.PeakGenerator` accepts ``negatives=None`` for a
  peaks-only training set with ``negative_ratio=0``; it used to fail
  inside tangermeme.

* The CUDA limit on reproducibility is documented. The fused convolution
  + normalization kernel accumulates its statistics with atomic adds,
  whose order varies between launches, so two seeded GPU runs share an
  initialization and an example order but are not bitwise equal. CPU
  runs with the same seed are bitwise identical.

Evaluation
~~~~~~~~~~

* **Measures that use the negatives.** ``cherimoya fit`` adds every
  ``negatives`` locus on the ``validation_chroms`` to the validation set,
  and ``cherimoya evaluate`` reads an optional ``negatives`` key, which
  the evaluate JSONs ``fit`` writes carry. Both report the count Pearson
  and MSE over peaks and negatives together and the AUROC and AUPRC of
  the predicted log counts at separating peaks from negatives, per
  signal group; the existing measures and the checkpoint criterion stay
  on the peaks. ``{name}.log`` gains ``Validation Count Pearson
  (Peaks+Negatives)``, ``Validation Count MSE (Peaks+Negatives)``,
  ``Validation AUROC`` and ``Validation AUPRC`` before ``Saved?``;
  ``{name}.detailed.log`` gains ``AUROC_g{i}`` and ``AUPRC_g{i}``; and the
  performance TSVs gain ``all_count_pearson``, ``all_count_spearman``,
  ``all_count_mse``, ``auroc`` and ``auprc``. They are empty or ``nan``
  where there are no negatives. In Python, ``labels_valid`` marks the
  negative rows, and ``trainer.callback_metrics`` gains
  ``valid_count_pearson_all``, ``valid_count_mse_all``, ``valid_auroc``
  and ``valid_auprc``.

* **``reverse_complement_average`` scrambled the channels of multi-group
  models.** Flipping the whole channel axis averaged, for groups
  ``[1, 2]``, the ATAC prediction into the TF's minus strand. The
  reverse complement now swaps strands within each group, as training
  does. Single-group models are unchanged.

* With ``summits: true``, validation and evaluation windows were
  centered on the peak midpoint while training windows were centered on
  the summit; both now use it (``evaluate`` gains a ``summits`` key).
  ``evaluate`` declares ``signals``, returns with a message when no
  locus falls on its ``chroms``, and handles a negatives file with
  nothing on them.

* :func:`~cherimoya.performance.calculate_performance_measures` dropped
  ``signal_groups`` for its ``within_peak_`` measures, so for a
  multi-group model they used a different count target from the outer
  measures, and it scored every count against the all-channel total when
  ``signal_groups`` did not match the count head; it now passes the
  groups through and raises on a mismatch. ``labels`` is documented.

Attribution
~~~~~~~~~~~

* The fused dilated convolution + per-example norm inside
  :class:`cherimoya.CheriBlock` lives on a
  :class:`~cherimoya.cheri.FusedDilatedConvNorm` submodule
  (``block.conv``), so DeepLIFT and SHAP have a concrete node to hook.
  The kernel, the dispatch and the numerics are unchanged, and nothing is
  registered against the node by default, so existing results do not
  change. Thanks @watiss! (#34)

* :mod:`cherimoya.deep_lift_shap` provides the rule a Cherimoya model
  needs before ``tangermeme.deep_lift_shap.deep_lift_shap`` can attribute
  it correctly; :func:`~cherimoya.deep_lift_shap.attribution_ops`, now
  public, returns it for ``additional_nonlinear_ops``. ``conv_norm_op``
  recomputes the convolution, applies the closed-form normalization
  rule tangermeme uses for ``torch.nn.LayerNorm``, and pushes the result
  back through the linear convolution. It reproduces the attributions
  of the model rewritten as ``F.conv1d`` plus ``LayerNorm`` to 1.5e-08
  on CPU and 7.5e-09 on CUDA, faster than that rewrite (4.85 against
  5.78 ms per sequence for a 9-layer, 128-filter model on an H200).
  Treating the op as linear is not safe in general: one block over a
  short window leaves a convergence delta a quarter of the prediction.
  Requires ``tangermeme >= 1.5.0``. On CUDA, check agreement against a
  decomposed model rather than the convergence delta, which comes from
  PyTorch's CUDA path and is not stable between processes.

* The profile head's product of its logits and their softmax is a
  tangermeme ``BilinearOp``, so DeepLIFT/SHAP through
  :class:`cherimoya.ProfileWrapper` converges with tangermeme's own
  rules. As a bare multiplication it was treated as linear, leaving a
  convergence delta larger than the prediction on a 2-layer model; with
  ``BilinearOp`` it is 1.6e-09. An elementwise rescale rule for the
  softmax scaling, as first proposed, drops the change wherever a logit
  does not move, because the softmax couples positions (#83). Compared
  with that rule, against *in silico* saturation mutagenesis on six
  trained models, the median per-locus Pearson rose from 0.399-0.449 to 0.651-0.721 for two ATAC-seq
  and one DNase-seq model and from 0.828-0.880 to 0.875-0.894 for three
  TF ChIP-seq models (Wilcoxon signed-rank p <= 2.6e-09 each), and the
  CPU-CUDA difference on a CTCF model fell from 6.9e-02 to 7.9e-06 of
  the largest attribution (#83). Thanks @bjmt! Forward outputs are
  unchanged.

* :class:`cherimoya.ProfileWrapper` and :class:`cherimoya.LogCountWrapper`
  take an optional ``group`` index, so one modality of a multi-group
  model can be attributed on its own (#52), and
  ``ExpectedCountsWrapper(ControlWrapper(model))`` works:
  :class:`~cherimoya.ControlWrapper` exposes ``signal_groups``.

* **``cherimoya seqlets`` emitted coordinates 857 bases to the left of
  the seqlets it found.** It converted positions in the 400 bp
  attributed slice as though they were in the 2114 bp extraction
  window, so a seqlet at slice positions 100-110 of ``chr1:10000-11000``
  was written as ``chr1:9543-9553`` rather than ``chr1:10400-10410``.
  The window is now read from the saved arrays. This also affected the
  pipeline's tomtom-lite annotation, which reads sequence at those
  coordinates; TF-MoDISco reads the attribution arrays and was not
  affected. Re-run ``cherimoya seqlets`` on existing ``.npz`` files to
  correct a run. ``seqlets`` also writes an empty BED rather than
  raising when no seqlets are found.

* ``cherimoya attribute`` extracted tangermeme's default 2114 bp
  whatever ``in_window`` said, and ignored ``exclusion_lists``; both now
  reach ``extract_loci``. The attributed slice is a new ``attr_window``
  key (default 400, the previous hard-coded slice). Dropping loci near a
  chromosome end no longer raises ``IndexError``: the ambiguous-base
  filter is projected back into peak space. Thanks @ramirc0! (#31)

Kernels and model
~~~~~~~~~~~~~~~~~

* **The training kernels were never autotuned.** Their 12 configs
  passed ``num_warps`` and ``num_stages`` as kernel arguments, where
  Triton overrides them, so every config launched with 4 warps and 3
  stages. On an H200 a training forward+backward at batch 64 became 1.69x
  faster for a 512-filter model in bf16 and 1.04x in fp32; 128-filter
  models are unchanged.

* **The first backward at any new** ``(C, L)`` **returned a wrong
  gradient.** ``_bwd_apply_kernel`` overwrites the scratch buffer it
  reads, and autotune's trials ran it repeatedly, so the real launch
  read garbage; the depthwise weight gradient was off by up to 4.9e-01
  against CPU autograd. It now declares ``restore_value=['Conv_ptr']``,
  and the error is 2.9e-03 or less, TF32 in the surrounding ``Linear``
  layers (2.0e-06 at ``'highest'`` matmul precision). This mattered most
  for attribution, where a fresh process hits each shape once.

* **Applying an EMA snapshot to a model in eval mode left the Cheri
  Block's cached MLP weights stale**, so on CUDA the convolution ran on
  the snapshot and the MLP on the previous weights: profile logits
  1.9e-2 off, about 2.5% of the signal, for ``model.eval();
  ema.apply_shadow(model)``. :class:`~cherimoya.EMA` no longer writes
  through ``.data``, and ``CheriBlock`` checks its weights' version
  counters, falling back to an inline cast when they moved; under
  ``torch.compile`` the check is skipped and ``Cherimoya.forward``
  rebuilds stale caches before the compiled region, which avoids a graph
  break that made the compiled eval forward 6-17% slower on torch 2.12.

* :class:`~cherimoya.cheri.CheriBlock` on CUDA read the wrong elements of
  a non-contiguous input (full models were not affected); ``.eval()``
  raised on a model loaded inside ``torch.inference_mode()``; and the
  inference megakernel failed to compile below 16 filters, which now take
  the fallback path.

CLI and pipeline
~~~~~~~~~~~~~~~~

* **The pipeline's marginalization inserted motifs into the peaks.** It
  copied the top-level ``loci`` before falling back to ``negatives``, so
  the fallback never applied. ``cherimoya marginalize`` also extracted
  tangermeme's default 2114 bp rather than its ``in_window``, ignored
  ``exclusion_lists``, ignored its ``random_state``, and did not sample
  under ``shuffle`` -- it permuted the first ``n_loci`` rows of the file.
  **Marginalization reports now use different background loci.**

* ``"skip": true`` ended the whole run rather than the step, because
  the subcommands honoured it with ``sys.exit()``; a top-level ``skip``
  still ran MACS3, ``bam2bw``, negative sampling and TF-MoDISco; and
  ``annotation_parameters.skip`` was ignored. All three now behave as
  documented.

* ``evaluate``, ``attribute`` and ``marginalize`` accept ``compile`` and
  ``compile_mode``, and the pipeline's top-level values reach every step
  that loads a model, including training and the evaluations; the
  documented ``compile: false`` fix for CUDA-graph errors was not
  reachable from the CLI.

* Pipeline JSONs may omit ``motifs`` and ``model``, which used to raise
  ``KeyError`` after training or ``Must provide value``; the
  "Must provide value" message says to write ``null``; ``"dry_run":
  true`` no longer crashes with a motif database; a ``loci`` given as a
  string no longer makes the negatives step read its first character;
  and a second pipeline run in one process no longer inherits the
  first's output names.

* ``pipeline-json -sf`` is parsed as a float, the ``--unstranded`` help
  no longer says the opposite, and ``install-skill --force`` refuses a
  ``--directory`` that is the bundled skill itself.

Compatibility
~~~~~~~~~~~~~

* **Existing checkpoints are unaffected, bit for bit.** The depthwise
  weight is still written to and read from ``state_dict`` under its
  historical ``conv_weight`` key, even though the parameter now lives at
  ``block.conv.conv_weight``, and loading accepts either spelling.
  Checkpoints round-trip with earlier versions in both directions, and
  block initialization draws from the RNG in the same order. Thanks
  @watiss! (#34)

* The parameter's *name* changes: ``named_parameters()`` reports
  ``blocks.N.conv.conv_weight`` rather than ``blocks.N.conv_weight``, so
  a lookup by the exact old name raises ``KeyError``. Substring matches,
  including the optimizer routing, and ``model.get_parameter`` are
  unaffected. ``CheriBlock.conv_weight`` remains as a read-only alias.

Packaging and installation
~~~~~~~~~~~~~~~~~~~~~~~~~~

* New dependencies: ``lightning>=2.6.1`` and ``scikit-learn>=1.7.2``.
  ``triton`` is a Linux-only dependency, since it publishes no wheels for
  macOS or Windows, which made cherimoya impossible to install there
  although the model runs without Triton. The ``tangermeme`` floor is
  ``>=1.5.0``; the old ``>=0.2.3`` admitted releases that could not run
  the package. The ``setuptools`` build floor is 77, which ``license =
  "MIT"`` needs.

* A container image is published to the GitHub Container Registry on
  every push to ``main`` (``ghcr.io/jmschrei/cherimoya``), built from
  ``uv.lock`` without dev dependencies. Thanks @ramirc0! (#27, #28, #29,
  #30)

* The installation guide covers ``sm_70`` GPUs such as the V100, which
  the default PyPI torch build no longer supports: install torch from
  the CUDA 12.6 index first. Thanks @ramirc0! (#81)

* A one-week ``exclude-newer`` window added to ``[tool.uv]`` with the
  0.2.1 version bump (#32) hid just-released dependencies from the
  resolver and is removed. Thanks @ramirc0! ``uv.lock`` now includes
  lightning, which the container needs to train.

* ``import cherimoya`` works from a source tree that was never installed,
  as on Read the Docs, where the training, DeepLIFT/SHAP and kernel API
  pages rendered empty. The sdist ships the whole test tree, and the
  README's images render on PyPI.

Documentation
~~~~~~~~~~~~~

* Training on several GPUs is documented in the CLI reference (GPU
  selection, memory, the schedule, SLURM), the Python tutorial,
  troubleshooting and the glossary. The README has a multi-GPU section
  with measured speedups.

* The three forward paths were documented as agreeing to "~1e-5
  max-abs". On the default model over 2114 bp, against a profile-logit
  scale of 0.73, they agree to 1.4e-04-2.5e-04 in fp32, 4.9e-04-5.9e-04
  in fp16 and 3.9e-03-5.0e-03 in bf16, and every page now says so. The
  receptive field is 1117 bp, not 1115.

* The docs, the bundled skill and the docstrings were checked against
  the code, and some forty statements corrected: defaults (``max_epochs``
  20, the ATAC shifts), file and key names, the autotune grids, the
  optimizers and loss weights, and advice to set ``min_counts`` and
  ``max_counts``, which ``fit`` never read. Links to the top-level
  re-exports such as :class:`cherimoya.Cherimoya` now resolve. Re-run
  ``cherimoya install-skill --force`` to pick up the skill's changes.

Tooling
~~~~~~~

* CI runs a strict Sphinx build and ``ruff``'s error-class rules on
  every pull request, and
  its pip cache is keyed on ``pyproject.toml``, so source-only
  dependencies are no longer rebuilt on every run. No hosted runner has
  a GPU; ``docs/development.rst`` says which checks, including the
  three-way forward parity, are run by hand.

* The test suite gained coverage for ``cherimoya negatives``, the
  attribute-to-seqlets seam, the compile keys, the pipeline's step
  wiring, the evaluate step after training and multi-device setup, and
  lost tests that could not fail, among them five compile-parity tests
  that ran eager on both sides under ``TORCH_COMPILE_DISABLE``. The CLI
  tests live under ``tests/commands/``, named after the modules they
  cover.

v0.2.0
------

Tooling
~~~~~~~

* Bundled a Claude Code agent skill under
  ``cherimoya_cli/skills/cherimoya`` (a ``SKILL.md`` plus a
  ``references/`` set) and shipped it as package data, so it installs
  with the ``cherimoya`` package. Added a ``cherimoya install-skill``
  subcommand that copies (or, with ``--symlink``, links) the bundled
  skill into a Claude Code skills directory (``~/.claude/skills`` by
  default), with ``--directory`` to pick another location and
  ``--force`` to overwrite an existing install.

Loss (**breaking** for stranded/multi-channel models)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Fixed the profile loss so a multi-channel signal group is normalized
  as a **single multinomial over its channels and length jointly**,
  rather than one independent per-channel multinomial per strand then
  averaged. Previously the relative additive offset between a stranded
  ``(+, -)`` pair's logits was an unconstrained gauge (a per-channel
  ``log_softmax`` over length is invariant to a per-channel shift), so a
  trained model could place that offset arbitrarily. At inference,
  :class:`cherimoya.wrappers.ExpectedCountsWrapper` distributes a
  group's predicted counts with a *joint* softmax across the group's
  channels and positions, which exponentiates that arbitrary offset and
  collapses nearly all predicted signal onto a single strand — the
  symptom being stranded TF models whose predictions came almost
  entirely from one strand. The loss now matches the wrapper's joint
  normalization, so the strand balance is a trained quantity.
* **Single-channel (unstranded) models are unaffected — bit-for-bit.**
  A joint softmax over a one-channel group is identical to a per-channel
  softmax over length, so ATAC-seq / DNase-seq losses, gradients, and
  training trajectories are unchanged and existing accessibility
  checkpoints need no retraining. Only groups with two or more channels
  (stranded TF / co-trained stranded modalities) change, and those
  models should be **retrained** to benefit from the fix.
* ``cherimoya.performance.calculate_performance_measures`` is
  unchanged: ``profile_pearson`` / ``profile_spearman`` are invariant to
  per-channel vs. joint normalization (both operate over the length axis
  and are scale-invariant), and ``profile_jsd`` re-normalizes each
  channel internally, so reported metrics are identical.

Training defaults
~~~~~~~~~~~~~~~~~

* The default training ``batch_size`` is now 64 (was 192), in the
  ``Cherimoya.fit`` method, the ``cherimoya.io.PeakGenerator`` generator,
  and the CLI ``fit_parameters`` defaults used by ``cherimoya fit`` /
  ``cherimoya pipeline``. The smaller batch lowers the training-time
  memory footprint; reduce ``batch_size`` further to 32 or 16 if you
  still run out of GPU memory.

v0.1.1
------

Data pipeline (**breaking**)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Fixed a reverse-complement bug in
  :class:`cherimoya.io.PeakNegativeSampler` that scrambled tracks when
  training on a mix of unstranded and stranded signals (e.g.
  co-training ATAC with a stranded TF). Previously,
  ``torch.flip(yi, [0, 1])`` flipped both the channel dimension and the
  length dimension, which was only correct when *every* track was
  unstranded (no-op channel flip) or *every* track was part of one
  stranded pair (clean +/- swap). With a mix of three or more tracks
  the channel flip cross-wired the modalities. The sampler now applies
  a per-group channel permutation (precomputed once from the group
  structure) plus a length-only flip, so each group's internal
  channels are swapped independently and groups never bleed into one
  another.
* The ``signals`` and ``controls`` API now accepts a **grouped** form
  in addition to a flat list. Each entry of the outer list is one
  group — either a ``str`` (one-channel unstranded group) or a
  ``list[str]`` (multi-channel group, e.g. a stranded ``(+, -)``
  pair). Example::

      signals = ["atac.bw", ["ctcf.+.bw", "ctcf.-.bw"]]

  *Breaking semantic change:* a flat list of N files is now
  interpreted as N independent **unstranded** groups, not as a single
  N-channel block. BPNet-style callers that previously passed
  ``["plus.bw", "minus.bw"]`` as a stranded pair must update to the
  nested form ``[["plus.bw", "minus.bw"]]``.
* Added :func:`cherimoya.io.normalize_signal_groups` and
  :func:`cherimoya.io.channel_permutation_from_groups` as the public
  helpers callers can use to convert between the grouped form and the
  flat (file-list, group-sizes) form, and to derive the per-group RC
  permutation.
* :func:`cherimoya.io.PeakGenerator`'s outlier filter is now
  per-group: it computes one 99th-percentile-times-1.2 threshold per
  signal group and drops a locus if it's an outlier in *any* group.
  Previously the threshold was computed over the sum of counts across
  all channels and the full length, which collapsed distinct
  modalities into one number — a TF with peaks two orders of
  magnitude higher than a co-trained ATAC track would dominate the
  threshold. The single-group case reduces exactly to the legacy
  behavior.
* The ``cherimoya batch`` command's ``signals`` JSON field is now a
  list of *per-model* signal specs, with each entry itself in the new
  grouped form. Stranded batch jobs that previously wrote
  ``signals=[[plus, minus], [plus, minus]]`` (two stranded models)
  must now write ``signals=[[[plus, minus]], [[plus, minus]]]`` — see
  the batch section of :doc:`cli` for details.
* Training now writes two log files instead of one. ``{name}.log``
  is the existing summary log (same columns as before, printed to
  stdout when ``verbose=True``). ``{name}.detailed.log`` is a new
  disk-only TSV that extends the summary columns with one
  ``ProfilePearson_g{i}`` and one ``CountPearson_g{i}`` column per
  signal group — useful for offline per-modality analysis. The
  detail log never prints to stdout, so models with hundreds of
  groups still get a readable terminal. Best-model selection
  continues to use the mean-across-groups count Pearson and is
  unchanged.
* ``cherimoya evaluate`` writes one row per signal group to its
  performance TSV. The seven columns are unchanged
  (``profile_mnll``, ``profile_jsd``, ``profile_pearson``,
  ``profile_spearman``, ``count_pearson``, ``count_spearman``,
  ``count_mse``); rows are in ``signal_groups`` order. Single-group
  models write exactly one row, byte-identical to the legacy
  ``.mean()``-of-everything line. Multi-group models write N rows
  for N groups, with no extra identifier column — pair the rows
  with the model's ``signal_groups`` to recover which row belongs
  to which modality.
* Every signal group now contributes one term to the loss
  regardless of how many channels it has. ``_mixture_loss``'s
  profile component combined a stranded ``(+, -)`` pair's two
  per-strand MNLLs into one per-group profile loss before
  Kendall-Gal weighting (this per-channel averaging was later
  replaced by a joint per-group multinomial — see the Unreleased
  entry above); ``lw0`` drops from shape ``(sum(signal_groups),)``
  to ``(len(signal_groups),)``, matching ``lw1``. The summary log's
  ``Validation Profile Pearson`` now reports the mean over groups
  of (mean over the group's channels) so the headline metric
  agrees with the loss weighting — no double-counting of stranded
  pairs. Single-track models (``signal_groups=[1]``) are
  unaffected: every shape and value collapses to ``(1,)`` as
  before.

Model (**breaking**)
~~~~~~~~~~~~~~~~~~~~

* The ``Cherimoya`` constructor now takes ``signal_groups`` (list of
  per-group channel counts) instead of ``n_outputs``.
  ``signal_groups`` controls both the profile head width
  (``sum(signal_groups)``) and the count head width (always
  ``len(signal_groups)``). So a stranded ``(+, -)`` pair emits two
  profile channels but a single count prediction — the per-strand
  counts are always tied. ``n_outputs`` is removed as a constructor
  kwarg; ``model.n_outputs`` is retained as a derived attribute equal
  to ``sum(signal_groups)``.
* Removed the ``single_count_output`` constructor flag. The count head
  is now always one prediction per signal group; the legacy
  "collapse every channel into one shared scalar" mode is gone
  because in the grouped formulation it conflates distinct biological
  modalities.
* Pre-grouping checkpoints (whose ``config`` dict stored ``n_outputs``
  / ``single_count_output``) no longer load. The project is too early
  to carry a back-compat shim; retrain with the new API.
* :func:`cherimoya.losses._mixture_loss` and
  :func:`cherimoya.performance.calculate_performance_measures` both
  accept an optional ``signal_groups`` argument. When supplied, the
  true counts are pooled per group before the count loss / count
  Pearson are computed, so a stranded pair contributes a single
  per-group target instead of one per strand.
* The profile head (``fconv``) is now a 75-bp convolution
  (``kernel_size=75``, padding 37) instead of a 1×1 pointwise
  convolution. The padding keeps it length-preserving, so the output
  window is still ``in_window - 2 * trimming`` and stays positionally
  aligned with the target; the wider kernel gives the head a local
  receptive field (37 bp each side) that matches the ``46`` constant in
  the default ``trimming``. Checkpoints saved with the 1×1 head do not
  load — the ``fconv`` weight shape changed from ``(n_outputs,
  n_filters, 1)`` to ``(n_outputs, n_filters, 75)``; retrain with the
  new head. For the default single-output model this adds ~9.5K
  parameters (``128 * 75`` vs ``128``), bringing the default 9-layer,
  128-filter model to ~610K parameters total.

Training defaults
~~~~~~~~~~~~~~~~~

* The default backbone width ``n_filters`` is now 128 (was 96), so the
  default 9-layer model has roughly 600K parameters (was ~340K). This
  applies to the ``Cherimoya`` constructor and the ``fit_parameters``
  defaults used by ``cherimoya fit`` / ``cherimoya pipeline``.
* The default training ``batch_size`` is now 192 (was 128), in both the
  ``Cherimoya.fit`` method, the ``cherimoya.io.PeakGenerator`` generator,
  and the CLI ``fit_parameters`` defaults. The 128-filter, 192-batch
  defaults still fit comfortably on a 16 GB GPU; reduce ``batch_size`` to
  128 or 64 if you run out of GPU memory.
* The default ``negative_ratio`` is now 0.25 (was 0.02), in both the
  ``cherimoya.io.PeakGenerator`` generator and the CLI ``fit_parameters``
  defaults, sampling more GC-matched background loci per peak each epoch.
* The default ``max_jitter`` for fitting is now 500 bp (was 50), in both
  the ``cherimoya.io.PeakGenerator`` generator and the CLI
  ``fit_parameters`` defaults. The jitter is absorbed by the flank
  between the default ``in_window`` (2114) and ``out_window`` (1000).

v0.1.0
------

Model
~~~~~

* Added a fully fused **forward-only inference megakernel** for the
  Cheri Block: conv + norm + MLP + residual in two GPU passes, with
  bf16 dot products. Used automatically when
  ``torch.is_grad_enabled()`` is ``False`` and the MLP hidden width is
  a multiple of 16, with automatic fallback to the training Triton
  path otherwise. Numerically equivalent to the training path within
  ~1e-5 max-abs at unit-scale outputs, and roughly 1.9× faster than
  the training-fwd path on H200 at the default model size.
* The inference megakernel's bf16 weight cast is now materialized at
  ``.eval()`` time as non-persistent buffers and refreshed by a
  ``load_state_dict`` post-hook, instead of cached inside the
  compiled forward. This fixes a
  ``RuntimeError: accessing tensor output of CUDAGraphs that has been
  overwritten`` that previously surfaced when running multiple model
  instances or reloading weights mid-process, and removes the need
  for ``compile=False`` / ``compile_mode='max-autotune-no-cudagraphs'``
  as a workaround for that specific error. **User-visible
  consequence:** call ``model.eval()`` before inference to hit the
  fast path; the megakernel still runs without ``.eval()`` but
  recomputes the cast inline per call (adds ~10-27% at small batch,
  under ~2% at production batch). See :doc:`benchmarks` for the
  breakdown.
* Generalized the Kendall-Gal loss-weight parameters ``lw0`` and
  ``lw1`` from scalars to per-track vectors. ``lw0`` is now shape
  ``(n_outputs,)`` (one weight per profile track) and ``lw1`` is shape
  ``(n_count_outputs,)`` (one weight per count-head output). For
  single-task models both shapes are ``(1,)``, matching the format of
  every pre-vector checkpoint — existing single-task checkpoints load
  without changes. The freeze threshold now uses
  ``|grad(lw0)|.mean() < 1`` so it doesn't scale with track count.
  ``_mixture_loss`` correspondingly returns per-track loss vectors
  instead of scalars.
* The training Triton kernel and the CPU fallback are unchanged.
  Existing trained checkpoints are bit-compatible.
* Replaced the learnable channel-wise scaling with a fixed
  ``residual_scale`` constant (default 0.15).
* Added an exponential moving average (EMA) of model weights during
  training; validation and saved checkpoints use the EMA-applied
  weights.
* Changed the final profile convolution to ``kernel_width=1``.
* Set the default model size to 96 filters.
* Tuned the Muon and AdamW learning rates and weight decay values
  for improved convergence (Muon ``lr=0.025, wd=0.01``; AdamW
  ``lr=0.004, wd=0.2``).
* Best-model selection now monitors the validation count Pearson
  correlation rather than the total validation loss.

API
~~~

* ``Cherimoya.save`` / ``Cherimoya.load`` checkpoints now use a
  config + state_dict payload that is robust to source-layout
  changes and loads with PyTorch's ``weights_only=True``. Older
  pickle-based checkpoints (``torch.save(model, ...)``) are not
  compatible and must be migrated or retrained.
* :class:`cherimoya.cherimoya.EMA` is now a public top-level symbol
  alongside :class:`cherimoya.Cherimoya` and
  :class:`cherimoya.CheriBlock`.
* Added a :mod:`cherimoya.wrappers` module exposing four public
  wrappers: :class:`cherimoya.ControlWrapper`,
  :class:`cherimoya.ProfileWrapper`, :class:`cherimoya.LogCountWrapper`,
  and :class:`cherimoya.ExpectedCountsWrapper`. ``ControlWrapper`` and
  ``ProfileWrapper`` are drop-in ports of the bpnet-lite wrappers;
  ``LogCountWrapper`` returns the per-group log-counts; and
  ``ExpectedCountsWrapper`` distributes each group's counts (``expm1``
  of the log-count) across its channels and positions via a joint
  softmax, so the expected counts summed over a group equal its
  predicted count. ``cherimoya attribute`` and ``cherimoya marginalize``
  now use these in place of ``bpnetlite``'s ``ControlWrapper``,
  ``CountWrapper``, and ``ProfileWrapper``, so the subcommands no longer
  import any wrappers from bpnet-lite.

Training
~~~~~~~~

* Default ``max_jitter`` for fitting lowered from 500 to 50.

Packaging and tooling
~~~~~~~~~~~~~~~~~~~~~

* Migrated from ``setup.py`` to ``pyproject.toml`` with ``uv``
  support.
* Refactored the CLI from a monolithic script into the
  ``cherimoya_cli`` modular package.
* Raised the minimum Python version to 3.10 and minimum PyTorch
  to 2.9.
* Added ``macs3``, ``bam2bw``, ``bpnet-lite``, ``triton``, and
  ``joblib`` as dependencies.
* Added a Sphinx documentation site hosted on Read the Docs.

v0.0.1
------

* Initial release of the Cherimoya model and pipeline.
* Includes the ``CheriBlock`` architecture and custom kernels.
* Features a dual-optimizer training strategy (AdamW + Muon).
* Implements a full end-to-end processing and modeling pipeline.
