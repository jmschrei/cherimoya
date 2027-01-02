CLI Reference
=============

Reference for every ``cherimoya`` subcommand, every command-line flag,
and every key of every JSON parameter file. Pulled from
``cherimoya_cli.defaults`` and the per-subcommand ``argparse`` setup;
update these tables when the source defaults change.

For a walkthrough of how the pieces fit together see
:doc:`tutorials/cli_pipeline`.


Common conventions
------------------

* Every subcommand except ``pipeline-json``, ``negatives`` and
  ``detect-shift`` is
  driven by a JSON file passed with ``-p``. Keys missing from the JSON
  fall back to the corresponding default in
  ``cherimoya_cli.defaults``, **except** for keys whose default is
  ``null``. Those must be present in the JSON, and writing ``null`` is
  how you say "a later step produces this" — so a ``pipeline`` JSON
  names ``sequences``, ``loci``, ``negatives``, ``signals`` and
  ``name``, setting to ``null`` any that MACS3 or the negatives step
  will produce. The exceptions are the keys that are optional by
  design, which may simply be left out: ``controls``, ``model``,
  ``motifs``, ``exclusion_lists``, ``early_stopping``,
  ``loss_weights``, ``progress_bar`` and ``warning_threshold``.
* The ``fit``, ``evaluate``, ``attribute``, ``seqlets`` and
  ``marginalize`` JSONs accept ``"skip": true`` to no-op the step. In
  the ``pipeline`` JSON, a top-level ``"skip": true`` no-ops the whole
  pipeline and ``annotation_parameters.skip`` skips the seqlet
  annotation; the MoDISco steps have no ``skip``. The ``pipeline`` JSON
  accepts ``"dry_run": true`` to print/emit the per-step JSONs without
  running any subprocess.
* List-valued keys (``signals``, ``controls``, ``loci``, ``negatives``,
  ``training_chroms``, ``validation_chroms``, ``test_chroms``,
  ``chroms``) accept
  multiple values. Single-string scalars are coerced to a one-element
  list internally in some places.
* Path-valued keys can be remote URLs (``http://``, ``https://``,
  ``s3://``, ``gs://``). Remote paths are streamed by ``figwig bam2bw``
  and ``tangermeme.io`` and skipped by the pre-flight existence check
  inside ``cherimoya pipeline``.
* A key that no command reads gives a warning that names the closest one that
  is read. A number or a boolean in quotes is an error.


cherimoya pipeline-json
-----------------------

Emit a fully-populated pipeline JSON from a small number of CLI
pointers.

.. list-table::
   :header-rows: 1
   :widths: 18 14 68

   * - Flag
     - Type
     - Description
   * - ``-s, --sequences``
     - path (required)
     - Reference genome FASTA.
   * - ``-i, --inputs``
     - path (repeatable, required)
     - Signal file (BAM/SAM/fragment file/bigWig). Repeat for multiple
       replicates.
   * - ``-c, --controls``
     - path (repeatable)
     - Optional control file. Repeat for multiple replicates.
   * - ``-p, --peaks``
     - path (repeatable)
     - Optional BED of peak coordinates. If omitted, MACS3 calls
       peaks.
   * - ``-neg, --negatives``
     - path (repeatable)
     - Optional BED of GC-matched negatives. If omitted, the pipeline
       samples them.
   * - ``-n, --name``
     - str (required)
     - Suffix used in intermediate filenames.
   * - ``-u, --unstranded``
     - flag
     - Treat signal as unstranded (single output track).
   * - ``-f, --fragments``
     - flag
     - Treat input as fragment files, not aligned reads.
   * - ``-ps, --pos_shift``
     - int
     - Shift applied to + strand reads (bp). Default 0.
   * - ``-ns, --neg_shift``
     - int
     - Shift applied to - strand reads (bp). Default 0.
   * - ``-m, --motifs``
     - path
     - MEME-format motif database. When set, tomtom-lite annotation
       and marginalization run, and the TF-MoDISco report, which runs
       either way, matches its patterns against it.
   * - ``-o, --output``
     - path (required)
     - Output JSON path.
   * - ``-pe, --paired_end``
     - flag
     - Treat input as paired-end. Sets the MACS3 file format
       (``BAMPE``); it is not passed to ``figwig bam2bw``.
   * - ``-sf, --scale_factor``
     - float
     - Multiplier on the raw read counts. Default 1 (no scaling).


cherimoya pipeline
------------------

Run an end-to-end pipeline from a JSON file.

CLI flags:

* ``-p, --parameters`` (required) — path to the pipeline JSON.

JSON schema (top-level keys, with defaults from
``default_pipeline_parameters``):

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``in_window``
     - 2114
     - Input window size (bp).
   * - ``out_window``
     - 1000
     - Output window size (bp).
   * - ``name``
     - ``null``
     - Suffix for intermediate filenames; required.
   * - ``model``
     - ``null``
     - Optional path to an existing ``.torch`` checkpoint. If set,
       skip the training step and use this model for downstream
       stages.
   * - ``dtype``
     - ``"float32"``
     - Tensor dtype for inference; can be ``"bfloat16"`` etc.
   * - ``device``
     - ``"cuda"``
     - Torch device for inference and training.
   * - ``compile``
     - ``true``
     - Whether every step that loads a model wraps its forward in
       ``torch.compile``. Set to ``false`` for an eager forward — the
       fix for a ``torch.compile`` or CUDA-graph error. The attribute
       step does not inherit it: ``attribute_parameters`` sets its own
       ``compile`` (``false``).
   * - ``compile_mode``
     - ``"max-autotune"``
     - The ``mode`` passed to ``torch.compile``. Useful alternatives are
       ``"max-autotune-no-cudagraphs"`` (same kernel autotuning, no
       CUDA-graph capture), ``"reduce-overhead"``, and ``"default"``,
       with which training runs can be repeated on a GPU; see
       :ref:`what a seed fixes <reproducibility>`. Ignored when
       ``compile`` is ``false``.
   * - ``batch_size``
     - 512
     - Batch size for inference stages. The attribute step sets its
       own (64) in ``attribute_parameters``, since for DeepLIFT/SHAP
       each item is a sequence-reference pair run forward and backward.
   * - ``verbose``
     - ``true``
     - Print per-step progress.
   * - ``random_state``
     - 0
     - Base RNG seed, inherited by the negatives, fit, attribute and
       marginalize steps. Seeds the choice of negatives, the model's
       initialization and the sampler's draw order.
       With ``null``, ``fit`` draws, prints and records its own, and the
       choice of negatives is not seeded.
   * - ``exclusion_lists``
     - ``null``
     - BED file(s) of regions to exclude.
   * - ``sequences``
     - ``null``
     - Reference genome FASTA. Required.
   * - ``loci``
     - ``null``
     - BED of peaks. If null, MACS3 calls peaks.
   * - ``negatives``
     - ``null``
     - BED of negatives. If null, GC-matched negatives are sampled.
       Those on the validation chromosomes are also scored in
       validation and evaluation (see `cherimoya fit`_).
   * - ``signals``
     - ``null``
     - Signal-track specification (BAM, bigWig or figwig files). Required.
       Accepts either a flat list — in which case each entry is its
       own one-channel (unstranded) group — or a structured list whose
       entries are each a ``str`` (one-channel group) or a
       ``list[str]`` (multi-channel group, e.g. a stranded
       ``(+, -)`` pair). Example: ``["atac.bw",
       ["ctcf.+.bw", "ctcf.-.bw"]]`` declares one unstranded ATAC group
       and one stranded CTCF group. The grouping decides how
       reverse-complement augmentation permutes channels (an unstranded
       group stays in place, a stranded pair swaps ``+`` and ``-``) and
       how many predictions the count head emits (one per group).
       ``["atac.bw"]`` is one group with one count prediction;
       ``[["ctcf.+.bw", "ctcf.-.bw"]]`` is one group with one count
       prediction shared across both strands. A stranded pair has to be
       nested: ``["plus.bw", "minus.bw"]`` is two independent unstranded
       groups. A figwig file gives every track it holds, and
       ``"atlas.fw#ctcf.+"`` gives one of them; see
       :ref:`figwig files <figwig-signals>`. MACS3 cannot read them, so
       ``loci`` is required with them. BAM, SAM, BED and fragment files
       are merged into one experiment, so give several as a flat list, and
       convert separate experiments to bigWigs first. See
       :doc:`multi_task`.
   * - ``controls``
     - ``null``
     - Optional list of control files. Same grouping rule as ``signals``.
   * - ``motifs``
     - ``null``
     - Optional MEME motif database. Inherited by the seqlet annotation,
       the MoDISco report and the marginalization step; ``null`` skips
       annotation and marginalization entirely. May be omitted.
   * - ``skip``
     - ``false``
     - If ``true``, the whole pipeline is a no-op.
   * - ``dry_run``
     - ``false``
     - If ``true``, write all per-step JSONs but do not run any
       subprocess.
   * - ``preprocessing_parameters``
     - (sub-dict, below)
     - Settings for MACS3 peak calling and ``figwig bam2bw``.
   * - ``fit_parameters``
     - (sub-dict, below)
     - Training parameters.
   * - ``attribute_parameters``
     - (sub-dict, below)
     - Attribution parameters.
   * - ``seqlet_parameters``
     - (sub-dict, below)
     - Seqlet calling parameters.
   * - ``annotation_parameters``
     - (sub-dict, below)
     - tomtom-lite annotation parameters.
   * - ``modisco_motifs_parameters``
     - (sub-dict, below)
     - TF-MoDISco motif discovery parameters.
   * - ``modisco_report_parameters``
     - (sub-dict, below)
     - TF-MoDISco report parameters.
   * - ``marginalize_parameters``
     - (sub-dict, below)
     - Marginalization parameters.


preprocessing_parameters
~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``unstranded``
     - ``false``
     - Produce a single unstranded bigWig instead of a ``+ / -`` pair.
   * - ``fragments``
     - ``false``
     - Treat input as fragment files.
   * - ``paired_end``
     - ``false``
     - Treat input as paired-end; affects MACS3 format.
   * - ``pos_shift``
     - 0
     - + strand shift (bp).
   * - ``neg_shift``
     - 0
     - - strand shift (bp).
   * - ``scale_factor``
     - 1
     - Multiplier on raw counts.
   * - ``read_depth``
     - ``false``
     - Pass ``-r`` to ``figwig bam2bw`` to scale by sequencing depth.
   * - ``n_jobs``
     - 8
     - The number of cores ``figwig bam2bw`` uses to convert reads to
       bigWigs, passed as its ``-p``. A negative number counts back
       from the number of CPUs, so ``-1`` uses all of them.
   * - ``callpeaks_format``
     - ``null``
     - MACS3 ``-f`` value. ``null`` auto-detects from the input file
       extension and ``paired_end`` flag.
   * - ``callpeaks_gsize``
     - ``"hs"``
     - MACS3 ``-g`` value (effective genome size). Use ``"mm"`` for
       mouse, a numeric value for other organisms.
   * - ``callpeaks_q``
     - 0.05
     - MACS3 q-value cutoff.
   * - ``verbose``
     - ``true``
     - Print per-step progress.


fit_parameters
~~~~~~~~~~~~~~

A key left out of this or any other ``*_parameters`` section takes the
value it has in the JSON that ``pipeline-json`` writes. If that is ``null``,
or the key is not in that JSON's section, it takes the pipeline's own value
of the key, such as ``dtype``, ``verbose`` or ``random_state``, and otherwise
the default listed here. Output files are named after ``name``.

An explicit ``null`` also takes the pipeline's own value, or else the
default, with these exceptions. ``test_chroms``, ``min_total_steps``,
``num_threads`` and ``group`` give it the meaning described for them. For
``chroms`` and ``n_loci`` it means all of them, and for
``warning_threshold`` no warning. In ``preprocessing_parameters`` only
``callpeaks_format`` can be ``null``, and ``n_seqlets`` of
``modisco_motifs_parameters`` cannot be.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``n_filters``
     - 128
     - Backbone channel width.
   * - ``n_layers``
     - 9
     - Number of Cheri Blocks.
   * - ``expansion``
     - 2
     - MLP expansion factor inside each Cheri Block.
   * - ``residual_scale``
     - 0.15
     - Fixed residual scalar.
   * - ``batch_size``
     - 64
     - Global training batch size, split evenly across ``devices``, so
       it must be divisible by ``devices``. Training raises an error if
       the training set holds fewer examples than one batch.
   * - ``muon_lr``
     - 0.025
     - Muon learning rate.
   * - ``muon_wd``
     - 0.03
     - Muon weight decay.
   * - ``adam_lr``
     - 0.001
     - AdamW learning rate.
   * - ``adam_wd``
     - 0.0
     - AdamW weight decay.
   * - ``lw_lr``
     - 0.001
     - SGD learning rate for the Kendall uncertainty weights
       (``lw0``, ``lw1``).
   * - ``lw_wd``
     - 0.0
     - SGD weight decay for the Kendall uncertainty weights.
   * - ``lw_momentum``
     - 0.9
     - SGD momentum for the Kendall uncertainty weights.
   * - ``n_warmup_epochs``
     - 2
     - Number of epochs over which the LR is linearly warmed up from
       1% of its target before cosine decay begins.
   * - ``negative_ratio``
     - 0.25
     - Negatives per peak per epoch.
   * - ``num_workers``
     - 1
     - Data-loading workers per device. With 1, a thread of the training
       process makes the batches. With more, processes do, which each hold
       a few batches of their own. With 0, the training loop makes them
       itself and waits for each. The batches are the same.
   * - ``num_threads``
     - 4
     - Threads PyTorch uses for CPU operations in each device's process,
       set before the data is loaded. A GPU fit does little CPU work
       there, loading the data and computing the count measures at the end
       of validation, and PyTorch's default of one thread per physical
       core runs it slower on a machine with many cores while taking those
       cores from other jobs.
       Raise it when training on the CPU, or set ``null`` to keep
       PyTorch's default, or with several devices to divide the machine's
       cores among them. The thread that makes the batches when
       ``num_workers`` is 1 uses as many of its own, up to four, and a
       loader process uses one.
   * - ``signal_dtype``
     - ``"auto"``
     - The dtype the signals are read into and held in, in host memory:
       ``"auto"``, or any integer or floating point dtype numpy and
       PyTorch share. With many tracks the signals are most of the
       memory a fit uses. ``"auto"`` holds signals that all come from
       :ref:`figwig files <figwig-signals>`, which record each track's
       dtype, in the narrowest dtype that holds every value of the
       tracks used, up to float32. Any others are held in float32,
       since a bigWig does not record whether its values are whole
       numbers; set the dtype for bigWigs of read counts.
       ``"uint16"`` takes half of float32's and holds read counts up to
       65,535 exactly; ``"uint8"`` takes a quarter and holds them up to
       255. The bigWigs are read straight into the dtype, and each batch
       becomes float32 on the device, so counts the dtype holds exactly
       train the same model. Other values are capped to the dtype's range
       or rounded to the nearest value it holds, with a warning that
       counts both, so do not set an integer dtype for normalized or
       otherwise fractional signal. Applies to the training and validation data and
       to the evaluations ``fit`` runs.
   * - ``control_dtype``
     - ``"auto"``
     - The same as ``signal_dtype``, for the ``controls``, which
       ``"auto"`` looks at on their own.
   * - ``early_stopping``
     - ``null``
     - Stop after N consecutive epochs with no validation count
       Pearson improvement. ``null`` trains the full ``max_epochs``.
   * - ``max_jitter``
     - 500
     - Maximum jitter (bp) for peak centers at training time: each
       epoch shifts every peak window by a whole number of bp from
       ``-max_jitter`` to ``+max_jitter``.
   * - ``reverse_complement``
     - ``true``
     - Augment training with reverse complements.
   * - ``reverse_complement_average``
     - ``false``
     - Evaluation-time RC averaging.
   * - ``max_epochs``
     - 20
     - Maximum training epochs. Raised at run time when it would buy
       fewer than ``min_total_steps`` optimizer steps.
   * - ``loss_weights``
     - ``null``
     - Fixed ``[w0, w1]`` for the profile and count terms, replacing the
       learned Kendall weights ``lw0`` / ``lw1``. When set, the profile
       loss is divided by each signal group's own batch-mean read depth
       first, and the ``lw_*`` optimizer becomes inert.
       ``[1.333, 0.274]`` reproduces the operating point the learned
       weights reach. ``null`` keeps the Kendall weights. Under
       ``verbose``, the two weights are printed in place of the
       ``lw_*`` optimizer's hyperparameters.
   * - ``min_total_steps``
     - 20000
     - Minimum optimizer steps for the run. An epoch is one pass over the
       peaks, so ``max_epochs`` alone buys a step count proportional to
       how many peaks an experiment has; this raises ``max_epochs`` until
       the run reaches this many steps. The learning rate schedules are
       laid out over the raised value, so they stretch with it. ``null``
       disables the floor.
   * - ``training_chroms``
     - hg38 default (chr2, chr4, chr5, chr7, chr9-19, chr21, chr22,
       chrX, chrY)
     - Chromosomes used for training.
   * - ``validation_chroms``
     - ``["chr8", "chr20"]``
     - Held-out chromosomes for validation. They choose the checkpoint
       and drive early stopping.
   * - ``test_chroms``
     - ``["chr1", "chr3", "chr6"]``
     - Held-out chromosomes evaluated once after training, for an
       estimate that took no part in choosing the checkpoint. ``null``
       skips the test evaluation. ``fit`` refuses to start if any two
       of the three lists share a chromosome.
   * - ``in_window`` / ``out_window``
     - 2114 / 1000
     - Input / output window sizes (bp).
   * - ``summits``
     - ``false``
     - Center loci on narrowPeak summit column.
   * - ``dtype``
     - ``"float32"``
     - Training precision, mapped to Lightning's ``"32-true"``,
       ``"bf16-mixed"`` (``"bfloat16"``) or ``"16-mixed"``
       (``"float16"``). The two half precisions run the forward pass
       under autocast, and ``"float16"`` also scales the loss.
   * - ``device``
     - ``"cuda"``
     - Training device, passed to Lightning as the accelerator
       (``"cuda"`` becomes ``"gpu"``).
   * - ``devices``
     - 1
     - Number of devices to train on; ``-1`` uses every visible device.
       More than one trains with DDP. See `Training on several devices`_.
   * - ``verbose``
     - ``false``
     - Print the run's setup and a table with one row per epoch (the
       columns ``Epoch``, ``Iteration``,
       ``Training Time``, ``Validation Time``, ``Training MNLL``,
       ``Training Count MSE``, ``Validation MNLL``, ``Validation Profile
       Pearson``, ``Validation Count Pearson``, ``Validation Count MSE``,
       ``Validation Count Pearson (Peaks+Negatives)``, ``Validation Count
       MSE (Peaks+Negatives)``, ``Validation AUROC``, ``Validation AUPRC``
       and ``Saved?``), and allow a progress bar. Left ``null`` here, the
       pipeline's top-level value is used.
   * - ``progress_bar``
     - ``null``
     - With ``verbose``, whether to draw Lightning's progress bar, with the
       latest validation profile and count Pearson to its right. ``null``
       draws it only when stdout is a terminal or a Jupyter kernel, so a
       run redirected to a file logs just the table. Several runs sharing
       one terminal overwrite each other's bars; set ``false`` for them.
   * - ``resume``
     - ``false``
     - Write ``{name}.resume.ckpt`` after every epoch, and continue from it
       when it exists. A ``fit`` that died is continued by running it
       again with the same JSON. The settings that shape the training must
       match the run that wrote the file, or ``fit`` stops and names the
       ones that differ. See :ref:`resuming a fit <resuming-a-fit>`.
   * - ``random_state``
     - 0
     - Base RNG seed. See :ref:`what a seed fixes <reproducibility>`.
       Left ``null`` here, the pipeline's top-level value is used.


attribute_parameters
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Key
     - Default
     - Description
   * - ``algorithm``
     - ``"deep_lift_shap"``
     - ``"deep_lift_shap"`` (DeepLIFT/SHAP against dinucleotide-shuffled
       references, with Cherimoya's DeepLIFT rules registered) or
       ``"saturation_mutagenesis"``. Both write arrays of the same
       shape.
   * - ``compile`` / ``compile_mode``
     - ``false`` / ``"max-autotune"``
     - Whether to ``torch.compile`` the model, for saturation mutagenesis
       only; DeepLIFT/SHAP always loads it uncompiled, since its backward
       hooks cause graph breaks and recompiles. Off by default because neither
       algorithm ran faster compiled, and compiling added 6–70 s to the
       first call.
   * - ``batch_size``
     - 64
     - Batch size. For DeepLIFT/SHAP this counts sequence-reference
       pairs, each run forward and backward.
   * - ``chroms``
     - training + validation chroms
     - Chromosomes to attribute.
   * - ``output``
     - ``"logcounts"``
     - Attribute to the log-counts, the profile (``"profile"``), or the
       profile's negative entropy (``"negative_entropy"``).
       ``"counts"``, the former name of ``"logcounts"``, is deprecated:
       it warns and will be removed in cherimoya 0.7.0.
   * - ``group``
     - 0
     - Index into the model's ``signal_groups`` of the one group to
       attribute. ``null`` attributes every group at once; DeepLIFT/SHAP
       rejects that for ``"logcounts"`` on a model with more than one group,
       since it attributes a single output.
   * - ``n_shuffles``
     - 20
     - DeepLIFT/SHAP: dinucleotide-shuffled references per sequence.
   * - ``warning_threshold``
     - 0.001
     - DeepLIFT/SHAP: warn when an example's attributions miss the
       change in prediction by more than this.
   * - ``random_state``
     - 0
     - DeepLIFT/SHAP: seed for the shuffled references. Left ``null``
       in a pipeline JSON, the pipeline's top-level value is used.
   * - ``in_window``
     - 2114
     - Width of the sequence window extracted per locus. Must match the
       window the model was trained at.
   * - ``attr_window``
     - 400
     - Width of the centred slice that is actually attributed, and the
       width of the arrays written to ``ohe_filename`` and
       ``attr_filename``. Saturation mutagenesis is one forward pass
       per alternate base per position, so for it this sets the cost
       of the step; DeepLIFT/SHAP attributes the whole ``in_window``
       and keeps this slice. Must not exceed ``in_window``.
   * - ``ohe_filename``
     - ``"attributions.ohe.npz"``
     - Output: one-hot encoded inputs, ``attr_window`` wide.
   * - ``attr_filename``
     - ``"attributions.attr.npz"``
     - Output: per-base hypothetical importance.
   * - ``idx_filename``
     - ``"attributions.idx.npy"``
     - Output: boolean mask back to the original loci list.
   * - ``dtype`` / ``device``
     - ``"float32"`` / ``"cuda"``
     - Inference dtype and device.
   * - ``fast``
     - ``true``
     - DeepLIFT/SHAP: whether
       :func:`cherimoya.deep_lift_shap.deep_lift_shap` may take its fast
       path, which runs several times faster on a GPU, is checked against
       tangermeme's ``deep_lift_shap`` on the first sequences of every
       job that uses it, and falls back to it with a warning when the two
       disagree (see :doc:`tutorials/attribution`). ``false`` always uses
       tangermeme's ``deep_lift_shap``. A ``dtype`` other than
       ``"float32"`` and saturation mutagenesis use tangermeme's functions
       either way.

seqlet_parameters
~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``threshold``
     - 0.01
     - Recursive seqlet p-value threshold.
   * - ``min_seqlet_len`` / ``max_seqlet_len``
     - 4 / 25
     - Minimum and maximum seqlet length (bp).
   * - ``additional_flanks``
     - 3
     - Flanking bases retained on each side.
   * - ``loci`` / ``chroms``
     - inherit from ``attribute_parameters``
     - The loci that were attributed, which give the seqlets their
       coordinates.
   * - ``verbose``
     - inherit
     - Whether to print the number of seqlets.
   * - ``ohe_filename`` / ``attr_filename`` / ``idx_filename``
     - inherit from ``attribute_parameters``
     - Inputs from the attribute step.
   * - ``output_filename``
     - ``"seqlets.bed"``
     - Output BED.


annotation_parameters
~~~~~~~~~~~~~~~~~~~~~

tomtom-lite (``ttl``) annotation runs only when ``motifs`` is set on
the top-level JSON.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``motifs``
     - inherit
     - MEME-format motif database.
   * - ``sequences``
     - inherit
     - Reference genome FASTA.
   * - ``seqlet_filename``
     - inherit
     - Seqlet BED from the seqlets step.
   * - ``n_score_bins``
     - 100
     - ``ttl -s``.
   * - ``n_median_bins``
     - 1000
     - ``ttl -m``.
   * - ``n_target_bins``
     - 100
     - ``ttl -a``.
   * - ``n_cache``
     - 250
     - ``ttl -c``.
   * - ``reverse_complement``
     - ``true``
     - Scan motifs in both orientations.
   * - ``n_jobs``
     - -1
     - Parallel workers; -1 uses all cores.
   * - ``output_filename``
     - ``"seqlets_annotated.bed"``
     - Output BED.


modisco_motifs_parameters / modisco_report_parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``n_seqlets``
     - 100000
     - Number of seqlets passed to ``modisco motifs``.
   * - ``output_filename``
     - ``"{name}_modisco_results.h5"``
     - HDF5 output of ``modisco motifs``.
   * - ``output_folder``
     - ``"{name}_modisco/"``
     - Directory output of ``modisco report``.
   * - ``motifs``
     - inherit
     - Motif database passed to ``modisco report -m`` (optional).


marginalize_parameters
~~~~~~~~~~~~~~~~~~~~~~

Skipped entirely when the top-level ``motifs`` is null.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``loci``
     - inherit ``negatives``
     - Background loci to insert motifs into.
   * - ``n_loci``
     - 100
     - Number of background loci per motif.
   * - ``attributions``
     - ``false``
     - Compute attributions on the inserted motif.
   * - ``batch_size``
     - 512
     - Inference batch size.
   * - ``shuffle``
     - ``false``
     - Draw the ``n_loci`` background loci at random from the whole
       file rather than taking the first ``n_loci`` rows. Because a
       sample cannot be drawn without seeing the population, this reads
       every locus in ``loci`` into memory before selecting; the
       unshuffled path stops at ``n_loci`` and does not.
   * - ``random_state``
     - 0
     - RNG seed for the locus shuffle. Left ``null`` here, the
       pipeline's top-level value is used.
   * - ``minimal``
     - ``true``
     - Use the minimal marginalization output format.
   * - ``output_filename``
     - ``"{name}_marginalize/"``
     - Output directory.


cherimoya fit
-------------

CLI flags:

* ``-p, --parameters`` (required) — path to a fit JSON.

JSON schema: the ``fit_parameters`` table above, plus ``name``
(required: the path prefix of every file ``fit`` writes), the input
keys ``sequences``, ``loci``, ``negatives``, ``signals``,
``controls`` and ``exclusion_lists``, and ``compile`` /
``compile_mode`` (defaults ``true`` / ``"max-autotune"``), which
apply to the training model and to both evaluations. On completion,
``fit`` evaluates the best checkpoint twice: on the
``validation_chroms``, writing ``{name}.validation.evaluate.json``
and ``{name}.validation.performance.tsv``, and on the
``test_chroms``, writing ``{name}.test.evaluate.json`` and
``{name}.test.performance.tsv``. The validation numbers come from the
chromosomes that chose the checkpoint; the test numbers do not. Each
evaluate JSON can be rerun with ``cherimoya evaluate -p``. With
``negatives`` set to ``null`` and ``negative_ratio`` to 0, ``fit``
trains on the peaks alone, and the validation measures that use
negatives are empty.

Training runs through :func:`cherimoya.training.fit` and writes four
files next to ``name`` (a fifth, ``{name}.resume.ckpt``, while it runs
with ``resume``; see :ref:`resuming a fit <resuming-a-fit>`):

* ``{name}.torch`` — the EMA weights from the epoch with the highest
  mean validation count Pearson.
* ``{name}.final.torch`` — the EMA weights at the end of training.
* ``{name}.log`` — one tab-separated row per epoch of training and
  validation measures, with the columns listed under ``verbose`` above.
* ``{name}.detailed.log`` — the same, plus one profile Pearson, count
  Pearson, AUROC and AUPRC column per signal group.

``fit`` stops with an error if the model predicts NaN or infinite counts
after an epoch; ``{name}.torch`` then holds the best epoch before it, if
there was one. If the process receives SIGTERM, as schedulers send at a
time limit, it exits with code 143. With several devices this holds when
the first process alone receives the signal. When the others receive it
too, Lightning can hang until the job is killed.

Validation uses the ``loci`` and every ``negatives`` locus on the
``validation_chroms``. The validation profile measures, the count
Pearson and MSE, and the checkpoint and early-stopping criterion are
computed on the peaks alone. The four columns before ``Saved?`` are the
count Pearson and MSE over peaks and negatives together, and the AUROC and
AUPRC of the predicted log counts at separating peaks from negatives,
each averaged over the signal groups. They are empty when
``negatives`` is ``null`` or has no locus on the validation
chromosomes. The AUPRC depends on the ratio of peaks to negatives in
the validation set.

Both checkpoints load with :meth:`cherimoya.Cherimoya.load`.
:doc:`multi_task` describes the two logs and how the per-group averages
are formed.


.. _resuming-a-fit:

Resuming a fit
~~~~~~~~~~~~~~

To make a run restartable, set ``"resume": true`` in the ``fit`` JSON
before it starts (``fit_parameters.resume`` for ``pipeline``). After a
crash, run the same command again:

.. code-block:: bash

	cherimoya fit -p fit.json     # the node dies partway through training
	cherimoya fit -p fit.json     # continues from the last finished epoch

With ``resume`` set to ``true``, ``fit`` rewrites ``{name}.resume.ckpt``
at the end of every epoch and removes it when the run finishes. The file
holds the live weights, the EMA weights, the optimizer and
learning-rate schedule state, the epoch and step counters, the best
validation score, the early-stopping count, whether the learned loss
weights have been frozen, the log rows and the sampler's seed. If it
exists when ``fit`` starts, training continues from the end of that
epoch. An epoch that was in progress is repeated from its start, and so
is the last one when the run died while writing its final checkpoints,
because no file is written after the epoch that ends a run. The
learning rates, schedule lengths, batch size, ``max_epochs``, precision,
model architecture and data sizes must be those of the run that wrote
the file. The file is not a model: ``Cherimoya.load`` does not read it.
A run started without ``resume`` cannot be continued. To start over
instead of continuing, delete ``{name}.resume.ckpt``.

A resumed run finishes with the weights of one that did not die when
both run on a CPU with one, two or four devices. On a GPU, which does
not repeat a run exactly even without a restart, it differs from an
uninterrupted run by about as much as two uninterrupted runs differ
from each other; this was checked on one and on four GPUs. On more than
two devices, ``resume`` also keeps DDP from regrouping its gradient
buckets after the first step, because with more than two devices the
averaged gradients depend on the grouping and a restarted run would take
its first step on a different one. This costs a pass over the autograd
graph each step: 0 to 2% of the step time on four GPUs for a
CATv1-size model (128 filters), and less than the run-to-run noise for a
BATv1-size one (32 filters). The file does not record the number of
devices, so a run can be resumed on a different number than wrote it. It
then ends nearer to the run on the original number than to one on the
new number, but is identical to neither.


.. _cli-several-devices:

Training on several devices
~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``devices`` other than 1, training uses DDP. ``batch_size`` is
the global batch and must be divisible by the number of devices; each
device takes an equal contiguous slice of every global batch, so
each step sees exactly the examples one device would. A trailing
partial global batch is dropped, on one device or several. Validation
is split across the devices without padding, and the metrics are
computed over the whole validation set.

Lightning starts every rank after the first by re-running the current
command, so everything in ``cherimoya fit`` before training runs once
per rank; only rank 0 prints and runs the evaluate step. With
``random_state`` set to ``null``, the ranks Lightning launches use the
seed rank 0 drew. In ``cherimoya pipeline``, when ``devices`` is not 1
the fit step runs as a separate ``python -m cherimoya_cli fit -p
{name}.fit.json`` process, so that the re-run command is the fit
rather than the whole pipeline.

What changes and what does not:

* **Which GPUs.** ``devices: N`` trains on the first ``N`` GPUs that
  are visible to the process; choose them with
  ``CUDA_VISIBLE_DEVICES``, e.g.
  ``CUDA_VISIBLE_DEVICES=2,3 cherimoya fit -p my_run.fit.json`` with
  ``devices: 2``.
* **Memory.** Each GPU holds ``batch_size / devices`` training
  examples, so the global batch can grow with the number of GPUs.
  Every rank loads the whole training and validation set into host
  memory, runs ``num_workers`` loader workers of its own and gives
  PyTorch's CPU operations ``num_threads`` threads, so host memory,
  workers and threads scale with ``devices``. ``signal_dtype`` lowers
  the memory of each copy.
* **The schedule.** A step is one global batch whatever the number of
  devices, so ``max_epochs``, ``min_total_steps`` and the warmup and
  decay lengths mean the same thing on one GPU or several.
* **The outputs.** The checkpoints, ``{name}.log``,
  ``{name}.detailed.log`` and the per-epoch table under ``verbose`` are
  written by rank 0 and have the same format as on one device.
* **The numbers.** Each step sees the same examples as on one device,
  but each GPU runs a smaller batch, which changes which kernels run
  at TF32 and bf16 precision; see :ref:`what a seed fixes
  <reproducibility>`.

Multi-GPU training needs a terminal or a batch script. Lightning
refuses the ``ddp`` strategy inside a Jupyter notebook, so
:func:`cherimoya.training.fit` with more than one device raises there.

**Under SLURM**, Lightning takes the processes from SLURM instead of
starting them itself. Request one task per GPU on a single node and
launch ``cherimoya fit`` with ``srun``::

   #SBATCH --nodes=1
   #SBATCH --gres=gpu:4
   #SBATCH --ntasks-per-node=4

   srun cherimoya fit -p my_run.fit.json    # with "devices": 4

Lightning raises an error when ``--ntasks-per-node`` differs from
``devices``. ``srun`` starts every rank at once, so with
``random_state`` set to ``null`` there is no draw for the others to
inherit; each rank derives the same seed from ``SLURM_JOB_ID`` and
``SLURM_STEP_ID`` instead, and rank 0 prints it. Run ``cherimoya fit``
rather than ``cherimoya pipeline`` under ``srun``, since every task
runs the whole command.


.. _cli-evaluate:

cherimoya evaluate
------------------

CLI flags:

* ``-p, --parameters`` (required) — path to an evaluate JSON.

JSON schema:

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``model``
     - ``null``
     - Path to a saved ``.torch`` checkpoint.
   * - ``sequences``
     - ``null``
     - Reference genome FASTA.
   * - ``loci``
     - ``null``
     - BED of evaluation loci.
   * - ``negatives``
     - ``null``
     - Optional BED of negatives, scored with the loci for the
       columns that use negatives. The key may be left out.
   * - ``controls``
     - ``null``
     - Optional list of control files (must match training). Same
       grouping rule as ``signals`` below.
   * - ``signals``
     - ``null``
     - Signal files to score against (must match training). Accepts
       the same flat-or-grouped form as ``fit``'s ``signals``. The
       per-group count pooling used to compute count metrics is
       recovered from the loaded model's checkpoint, so passing the
       structured form is recommended but not required.
   * - ``signal_dtype`` / ``control_dtype``
     - ``"auto"`` / ``"auto"``
     - The dtypes the signals and controls are read into and held in, as
       for ``fit``.
   * - ``chroms``
     - ``["chr8", "chr20"]``
     - Held-out chromosomes.
   * - ``in_window`` / ``out_window``
     - 2114 / 1000
     - Window sizes (must match training).
   * - ``batch_size``
     - 512
     - Inference batch size.
   * - ``reverse_complement_average``
     - ``false``
     - Run predictions on RC inputs and average the results. The RC
       swaps the strands within each group, as training does: the
       signal grouping comes from the checkpoint and the control
       grouping from ``controls``.
   * - ``summits``
     - ``false``
     - Center the loci on the narrowPeak summit column, as ``fit`` does
       with the same key. Negatives are always midpoint-centered.
   * - ``device`` / ``dtype``
     - ``"cuda"`` / ``"float32"``
     - Inference device and dtype.
   * - ``compile`` / ``compile_mode``
     - ``true`` / ``"max-autotune"``
     - Passed through to :meth:`cherimoya.Cherimoya.load`. Also
       accepted by ``marginalize``, and by ``attribute`` when
       ``algorithm`` is ``"saturation_mutagenesis"`` (where ``compile``
       defaults to ``false``). See the pipeline
       table above.
   * - ``exclusion_lists``
     - ``null``
     - Optional regions to exclude.
   * - ``performance_filename``
     - ``"performance.tsv"``
     - TSV with one row per signal group.

The TSV columns are
``profile_mnll``, ``profile_jsd``, ``profile_pearson``,
``profile_spearman``, ``count_pearson``, ``count_spearman``,
``count_mse``, computed on the ``loci`` alone, then
``all_count_pearson``, ``all_count_spearman``, ``all_count_mse``,
computed on the loci and negatives together, and ``auroc`` and
``auprc``, for the predicted log counts separating the loci from the
negatives. The last five are ``nan`` without negatives. The evaluate
JSONs ``fit`` writes carry its ``negatives``, so the pipeline's
evaluations include them. When no locus falls on ``chroms``,
``evaluate`` prints a message and writes no file. The file has one data
row per signal group, in
``signal_groups`` order — for a single-group model (the default) this
is a single row holding the same per-group mean that
``calculate_performance_measures`` returns; for a multi-group model
row ``i`` corresponds to ``signal_groups[i]``. Profile metrics are
the mean of the metric over (validation loci × the group's
channels); count metrics are read directly from the per-group
``(n_groups,)`` tensors. See :doc:`multi_task` for an in-depth
description.


cherimoya attribute
-------------------

CLI flags:

* ``-p, --parameters`` (required) — path to an attribute JSON.

Computes DeepLIFT/SHAP attributions by default, or saturation
mutagenesis with ``"algorithm": "saturation_mutagenesis"``; see
:doc:`tutorials/attribution`.

JSON schema: the ``attribute_parameters`` table above, plus
``model``, ``sequences``, ``loci`` and ``exclusion_lists``.


cherimoya seqlets
-----------------

CLI flags:

* ``-p, --parameters`` (required) — path to a seqlets JSON.

JSON schema: the ``seqlet_parameters`` table above. Loci that ``attribute`` excluded are
already marked in its index file, so ``seqlets`` takes no
``exclusion_lists``.

The emitted BED is in the same coordinate system as ``loci``. Seqlet
positions are relative to the attribution array, which covers a slice
centred on each locus rather than the full extraction window, so every
seqlet falls inside the slice that ``attribute`` scored.


cherimoya marginalize
---------------------

CLI flags:

* ``-p, --parameters`` (required) — path to a marginalize JSON.

JSON schema: the ``marginalize_parameters`` table above, plus
``sequences``, ``model``, ``motifs``, ``in_window`` (the model's
input width; default 2114) and ``exclusion_lists``. ``out_window`` is
accepted and has no effect, as the model sets the width of its output.


cherimoya negatives
-------------------

Sample GC-matched negative regions for a peak file. All flags are
direct CLI arguments (no JSON):

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Flag
     - Type
     - Description
   * - ``-i, --peaks``
     - path (required)
     - Peak BED.
   * - ``-f, --fasta``
     - path
     - Reference genome FASTA.
   * - ``-b, --bigwig``
     - path
     - Optional signal bigWig (used to set a minimum-counts threshold
       on negatives via ``--beta``).
   * - ``-o, --output``
     - path (required)
     - Output BED.
   * - ``-l, --bin_width``
     - float
     - GC bin width to match. Default 0.02.
   * - ``-n, --max_n_perc``
     - float
     - Maximum fraction of ``N`` bases allowed per locus. Default 0.1.
   * - ``-a, --beta``
     - float
     - Multiplier on the minimum peak counts when filtering negatives
       by signal. Default 0.5.
   * - ``-w, --in_window``
     - int
     - Window over which GC content is calculated. Default 2114.
   * - ``-x, --out_window``
     - int
     - Window over which the signal of ``--bigwig`` is summed. Default
       1000.
   * - ``--random_state``
     - int
     - Seed for choosing among the regions that match. Default 0.
   * - ``-v, --verbose``
     - flag
     - Print per-step progress.


cherimoya detect-shift
----------------------

Measure the read shift a BAM or fragment file already carries, from the
base composition around plus-strand read starts and minus-strand read ends
on one chromosome, and print the result as JSON on standard output. All
flags are direct CLI arguments (no JSON):

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Flag
     - Type
     - Description
   * - ``-i, --input``
     - path (required)
     - A coordinate-sorted BAM, or a fragment file (TSV or BED,
       optionally gzipped). SAM and CRAM are not read.
   * - ``-s, --sequences``
     - path (required)
     - Indexed reference FASTA.
   * - ``-a, --assay``
     - ``atac`` or ``dnase``
     - Which measurement gives the verdict. Default ``atac``.
   * - ``-c, --chrom``
     - str
     - Chromosome to measure. Default is the first with at least 1,000
       reads.
   * - ``-r, --max_reads``
     - int
     - Most reads (BAM) or fragments to read from the chromosome.
       Default 2000000.
   * - ``-w, --window``
     - int
     - Bases on each side of an anchor to profile. Default 20.

Two measurements are always in the output.

* ``start_axis`` and ``end_axis`` are the offsets of the
  reverse-complement symmetry axis of the base profile, from a plus-strand
  read's start and from a minus-strand read's last covered base, with a
  margin for each (the next best score over the best). Unshifted ATAC-seq
  reads give (+4, -4), reads shifted +4/-5 give (0, +1) and reads shifted
  +4/-4 give (0, 0). They need a bias that is symmetric about its centre.
* ``strand_offset`` is the offset at which the profile around plus-strand
  starts matches the reverse complement of the profile around minus-strand
  ends, with a margin. ``net_shift`` is its negative, which is
  ``pos_shift + neg_shift`` of ``figwig bam2bw`` for a file whose raw reads
  have offset 0. It does not say which strand moved.

``verdict`` is ``none``, ``+4/-4`` or ``+4/-5`` for ``--assay atac``
(from the axes, each margin at least 1.5), and ``none`` (offset 0) or
``0/+1`` (offset -1) for ``--assay dnase`` (from the strand offset, margin
at least 5). Anything else is ``inconclusive``. The JSON also carries the
scores, the minimum start on the chromosome, the mode of the fragment
length (null for single-end reads) and an ``evidence`` string.

The exit code is 0 on a verdict, 1 on ``inconclusive`` and 2 when no
measurement can be made (fewer than 1,000 starts or ends, a chromosome
missing from the FASTA, SAM or CRAM input, or a file that cannot be read).


cherimoya install-skill
-----------------------

Install the bundled Cherimoya agent skill for `Claude Code
<https://claude.com/claude-code>`_ into your skills directory, creating
``cherimoya/`` inside it. The skill teaches the assistant to drive this CLI
and the Python API — working out which inputs you have, choosing
assay-appropriate settings, calling the right subcommands, and interpreting
outputs — and to ask clarifying questions when an input is ambiguous.

CLI flags:

* ``-d, --directory`` — skills directory to install into. Default
  ``~/.claude/skills``.
* ``--symlink`` — symlink the packaged skill instead of copying it, so
  in-place edits are reflected without reinstalling. Breaks if the install
  location moves.
* ``-f, --force`` — overwrite an existing installation at the destination.

Restart Claude Code (or reload skills) to pick it up.
