CLI Reference
=============

Every ``cherimoya`` subcommand with its command-line flags and the keys of
its JSON parameter file. The defaults of the JSON files are in
``cherimoya_cli/defaults.py``. For how the commands fit together, see
:doc:`tutorials/cli_pipeline`.

``cherimoya --version`` prints the installed version, and ``cherimoya
<command> --help`` the flags of a command.


.. _cli-conventions:

Common conventions
------------------

* ``pipeline``, ``fit``, ``evaluate``, ``attribute``, ``seqlets`` and
  ``marginalize`` read a JSON file, given with ``-p`` / ``--parameters``,
  which is required and is their only flag. ``pipeline-json``,
  ``negatives``, ``detect-shift`` and ``install-skill`` take command-line
  flags and no JSON.
* A key that is missing from the JSON takes its default, **except** a key
  whose default is ``null``, which has to be there. Writing ``null`` for it
  says that a later step produces the file, so a ``pipeline`` JSON names
  ``sequences``, ``loci``, ``negatives``, ``signals`` and ``name``, with
  ``null`` for the ``loci`` and ``negatives`` that MACS3 and the negatives
  step should make. The keys that are optional by design may be left out:
  ``controls``, ``model``, ``motifs``, ``exclusion_lists``,
  ``early_stopping``, ``loss_weights``, ``progress_bar`` and
  ``warning_threshold``.
* A key that no command reads gives a warning that names the closest one that
  is read. A number or a boolean in quotes is an error.
* ``"skip": true`` in the JSON of a command makes the command do nothing. In a
  ``pipeline`` JSON it can also be set in ``fit_parameters``,
  ``attribute_parameters``, ``seqlet_parameters``, ``annotation_parameters``
  and ``marginalize_parameters``. A skipped step leaves its files unwritten,
  and the later steps still look for them.
* ``signals``, ``controls``, ``loci``, ``negatives``, ``exclusion_lists`` and
  the lists of chromosomes take several values as a list. Several files of
  loci are interleaved into one set.
* **Remote files.** ``signals`` and ``controls`` can be ``http://``,
  ``https://``, ``s3://`` or ``gs://`` URLs of BAM files, which ``figwig
  bam2bw`` streams, as long as ``loci`` is given, because MACS3 only reads
  local files. BED files of loci, negatives and exclusion lists can be
  ``http://`` or ``https://`` URLs. ``sequences``, ``motifs``, fragment files
  and bigWigs have to be local files, and ``cherimoya pipeline`` refuses a URL
  for them before it runs anything. It does not check that the other URLs
  exist, so a wrong one fails at the step that opens it.


cherimoya pipeline-json
-----------------------

Write a pipeline JSON, with every setting in it, from a few flags.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Flag
     - Type
     - Description
   * - ``-s, --sequences``
     - path (required)
     - Reference genome FASTA.
   * - ``-i, --inputs``
     - path (repeatable, required)
     - Signal file: a BAM, SAM or fragment file, or a bigWig. Files of reads
       are merged, so repeat the flag for the replicates of one experiment.
       Each bigWig is an output of its own: merge replicates first, and nest a
       stranded pair in the JSON.
   * - ``-c, --controls``
     - path (repeatable)
     - Control file.
   * - ``-p, --peaks``
     - path (repeatable)
     - BED file of peaks. Without it, MACS3 calls peaks.
   * - ``-neg, --negatives``
     - path (repeatable)
     - BED file of GC-matched negatives. Without it, the pipeline samples
       them.
   * - ``-n, --name``
     - str (required)
     - Prefix of the name of every file the pipeline writes. It can include
       a folder.
   * - ``-u, --unstranded``
     - flag
     - Make one unstranded track rather than one per strand.
   * - ``-f, --fragments``
     - flag
     - The inputs are fragment files, both of whose ends count, rather than
       aligned reads. Do not set it for a BAM.
   * - ``-ps, --pos_shift``
     - int
     - Shift of + strand reads (bp). Default 0.
   * - ``-ns, --neg_shift``
     - int
     - Shift of - strand reads (bp). Default 0.
   * - ``-m, --motifs``
     - path
     - MEME file of motifs. With it, the seqlets are annotated and the
       motifs marginalized, and the TF-MoDISco report, which is made either
       way, compares its patterns with them.
   * - ``-o, --output``
     - path (required)
     - The JSON to write.
   * - ``-pe, --paired_end``
     - flag
     - The BAMs are paired-end. This sets the format MACS3 reads (``BAMPE``)
       and is not passed to ``figwig bam2bw``.
   * - ``-sf, --scale_factor``
     - float
     - Multiplier on the read counts of the signals. Default 1.


cherimoya pipeline
------------------

Run every step from reads to motifs, from one JSON file. The steps and the
files they write are listed in :doc:`tutorials/cli_pipeline`.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``name``
     - ``null``
     - Prefix of the name of every file the pipeline writes; required. Its
       folder is created if it does not exist.
   * - ``sequences``
     - ``null``
     - Reference genome FASTA; required.
   * - ``loci``
     - ``null``
     - BED file(s) of peaks. If ``null``, MACS3 calls peaks, for which the
       signals have to be local files of reads.
   * - ``negatives``
     - ``null``
     - BED file(s) of negatives. If ``null``, GC-matched negatives are
       sampled.
   * - ``signals``
     - ``null``
     - The signal files; required. Either files of reads (BAM, SAM, BED or
       fragment files), which are merged into one experiment and converted to
       bigWigs, or bigWig and :ref:`figwig <figwig-signals>` files, but not
       both kinds. Each entry of the list is a group: a ``str`` is one
       unstranded track, and a nested list such as
       ``["ctcf.+.bw", "ctcf.-.bw"]`` is a stranded pair. A pair has to be
       nested, since ``["plus.bw", "minus.bw"]`` is two unstranded groups.
       See :doc:`multi_task`.
   * - ``controls``
     - ``null``
     - The control files, in the same form as ``signals``. An empty list means
       none.
   * - ``exclusion_lists``
     - ``null``
     - List of BED files. Loci that overlap their regions are left out.
   * - ``motifs``
     - ``null``
     - MEME file of motifs for the seqlet annotation, the TF-MoDISco report
       and the marginalization. ``null`` skips the annotation and the
       marginalization.
   * - ``model``
     - ``null``
     - A saved ``.torch`` model. If given, the fit is skipped and the later
       steps use this model.
   * - ``in_window`` / ``out_window``
     - 2114 / 1000
     - Widths of the input sequence and of the predicted profile (bp).
   * - ``batch_size``
     - 512
     - Batch size of the marginalization. The fit and attribute steps have
       their own.
   * - ``dtype``
     - ``"float32"``
     - Precision of the training and of the attributions, ``"float32"``,
       ``"bfloat16"`` or ``"float16"``.
   * - ``device``
     - ``"cuda"``
     - The device of every step that runs a model.
   * - ``compile``
     - ``true``
     - Whether to run the model through ``torch.compile``. ``false`` is the
       fix for an error from ``torch.compile`` or CUDA graphs. The attribute
       step has its own ``compile``.
   * - ``compile_mode``
     - ``"max-autotune"``
     - The ``mode`` given to ``torch.compile``. The alternatives are
       ``"max-autotune-no-cudagraphs"`` (the same autotuning without CUDA
       graphs), ``"reduce-overhead"`` and ``"default"``, with which a
       training run can be repeated on a GPU; see
       :ref:`what a seed fixes <reproducibility>`.
   * - ``random_state``
     - 0
     - Seed of the negatives, the fit, the shuffled references and the
       marginalization. With ``null``, ``fit`` draws, prints and records its
       own, and the choice of negatives is not seeded.
   * - ``verbose``
     - ``true``
     - Print the progress of each step.
   * - ``skip``
     - ``false``
     - Do nothing.
   * - ``dry_run``
     - ``false``
     - Check the inputs and write the JSON of each step without running
       anything. The input files have to exist. Whether there is a GPU and
       whether the tools are installed is not checked.

The other keys are the sections below, one per step.


How a section's settings are chosen
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A section may be left out or list only the keys to change. A key that a
section leaves out has the value that ``pipeline-json`` writes for it. A value
of ``null``, or a key that is not in that JSON's section, takes the
pipeline's own value of the same name, such as ``dtype`` or ``verbose``, and
otherwise the default of the step's command. The tables write *inherit* for
the settings that the pipeline fills in this way or from the files of an
earlier step, with the default of the command itself in parentheses.

``null`` is a setting of its own for some keys: ``test_chroms`` (no test
evaluation), ``min_total_steps`` (no minimum), ``num_threads`` (PyTorch's own
number), ``group`` (every group), ``chroms`` and ``n_loci`` (all of them), and
``warning_threshold`` (no warning). The ``chroms`` of ``seqlet_parameters``
are an exception: ``null`` takes those of the attribute step. In ``preprocessing_parameters`` only
``callpeaks_format`` can be ``null``, and ``n_seqlets`` of
``modisco_motifs_parameters`` cannot be.


preprocessing_parameters
~~~~~~~~~~~~~~~~~~~~~~~~

Settings of MACS3 and ``figwig bam2bw``. They are used only for signals and
controls that are files of reads.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``unstranded``
     - ``false``
     - Make a single unstranded bigWig instead of a ``+`` / ``-`` pair.
   * - ``fragments``
     - ``false``
     - The inputs are fragment files, both of whose ends count. Leave it
       ``false`` for BAMs, paired-end ones included.
   * - ``paired_end``
     - ``false``
     - The BAMs are paired-end, for MACS3.
   * - ``pos_shift`` / ``neg_shift``
     - 0 / 0
     - Shifts of the + and - strand reads (bp).
   * - ``scale_factor``
     - 1
     - Multiplier on the read counts of the signals, but not of the controls.
   * - ``read_depth``
     - ``false``
     - Divide by the total read depth (``-r`` of ``figwig bam2bw``).
   * - ``n_jobs``
     - 8
     - The cores that ``figwig bam2bw`` uses. A negative number counts back
       from the number of CPUs, so ``-1`` is all of them.
   * - ``callpeaks_format``
     - ``null``
     - ``-f`` of MACS3. ``null`` takes it from the extension of the first
       signal file, with ``PE`` added for ``paired_end``, or ``FRAG`` for
       ``fragments``.
   * - ``callpeaks_gsize``
     - ``"hs"``
     - ``-g`` of MACS3, the effective genome size: ``"hs"``, ``"mm"``, or a
       number for other organisms.
   * - ``callpeaks_q``
     - 0.05
     - ``-q`` of MACS3, the largest q-value of a peak.
   * - ``verbose``
     - ``true``
     - Print the progress of these steps.


fit_parameters
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``n_filters``
     - 128
     - Channels of the model.
   * - ``n_layers``
     - 9
     - Number of Cheri Blocks.
   * - ``expansion``
     - 2
     - The hidden width of each block's MLP, as a multiple of ``n_filters``.
   * - ``residual_scale``
     - 0.15
     - The constant each block's output is multiplied by.
   * - ``batch_size``
     - 64
     - Examples per step over all ``devices``, by which it must be
       divisible. It is an error for the training set to hold fewer examples
       than one batch.
   * - ``max_epochs``
     - 20
     - Number of passes over the peaks. It is raised when it would give fewer
       than ``min_total_steps`` steps.
   * - ``min_total_steps``
     - 20000
     - The fewest optimizer steps to train for, counting a partial last batch
       of each epoch, which training drops. The steps in an epoch are
       proportional to the number of peaks, so this raises ``max_epochs`` for
       experiments with few of them. The learning rate schedules cover the
       raised number. ``null`` sets no minimum.
   * - ``early_stopping``
     - ``null``
     - Stop after this many epochs in a row without a better validation count
       Pearson. ``null`` trains for every epoch.
   * - ``n_warmup_epochs``
     - 2
     - Epochs over which the learning rates rise linearly from 1% of their
       value, before a cosine decay.
   * - ``muon_lr`` / ``muon_wd``
     - 0.025 / 0.03
     - Learning rate and weight decay of Muon. :doc:`architecture` says which
       parameters each optimizer trains.
   * - ``adam_lr`` / ``adam_wd``
     - 0.001 / 0.0
     - Learning rate and weight decay of AdamW.
   * - ``lw_lr`` / ``lw_wd`` / ``lw_momentum``
     - 0.001 / 0.0 / 0.9
     - Learning rate, weight decay and momentum of the SGD optimizer of the
       learned loss weights ``lw0`` and ``lw1``.
   * - ``loss_weights``
     - ``null``
     - Fixed weights ``[w0, w1]`` of the profile and count losses, in place of
       the learned ones. The profile loss of each signal group is then divided
       by the group's mean read depth in the batch first.
       ``[1.333, 0.274]`` reproduces the operating point the learned weights
       reach.
   * - ``negative_ratio``
     - 0.25
     - Negatives per peak in each epoch. 0 trains on the peaks alone.
   * - ``max_jitter``
     - 500
     - Each epoch shifts every peak by a whole number of bp drawn from
       ``-max_jitter`` to ``+max_jitter``. Negatives are not shifted.
   * - ``reverse_complement``
     - ``true``
     - Reverse complement each example with a probability of one half.
   * - ``reverse_complement_average``
     - ``false``
     - Average the predictions of both strands in the evaluations that ``fit``
       runs at its end.
   * - ``summits``
     - ``false``
     - Center the peaks on the summit column of a narrowPeak file rather than
       on their middle.
   * - ``training_chroms``
     - chr2, chr4, chr5, chr7, chr9-19, chr21, chr22, chrX, chrY
     - Chromosomes to train on. The defaults of the three lists are for
       the human genome.
   * - ``validation_chroms``
     - chr8, chr20
     - Chromosomes that choose the checkpoint and drive early stopping.
   * - ``test_chroms``
     - chr1, chr3, chr6
     - Chromosomes evaluated once after training, which take no part in
       choosing the checkpoint. ``null`` skips this evaluation. It is an error
       for two of the three lists to share a chromosome.
   * - ``signal_dtype``
     - ``"auto"``
     - The dtype the signals are held in, in host memory, where they are most
       of what a fit with many tracks uses: ``"auto"`` or an integer or
       floating point dtype that numpy and PyTorch share. ``"auto"`` holds
       signals that all come from :ref:`figwig files <figwig-signals>`, which
       record the dtype of each track, in the narrowest dtype that holds every
       value, up to float32, and any others in float32, since a bigWig does not
       record whether its values are whole numbers. For bigWigs of read
       counts, ``"uint16"`` takes half the memory and holds counts up to
       65,535, and ``"uint8"`` takes a quarter and holds them up to 255.
       Each batch becomes float32 on the device, so counts that the dtype
       holds train the same model. Other values are capped or rounded, with a
       warning that counts both, so do not set an integer dtype for normalized
       signal. The evaluations that ``fit`` runs use it too.
   * - ``control_dtype``
     - ``"auto"``
     - The same for the controls, which ``"auto"`` looks at on their own.
   * - ``num_workers``
     - 1
     - Data-loading workers per device. 1 is a thread of the training process.
       More are processes, which each hold a few batches of their own. With 0,
       the training loop makes the batches itself and waits for each. The
       batches are the same.
   * - ``num_threads``
     - 4
     - Threads PyTorch uses for CPU operations in the process of each device.
       PyTorch's own default of one per physical core runs a fit on a GPU,
       which does little on the CPU, slower on a machine with many cores, and
       takes the cores from other jobs. Raise it to train on the CPU. ``null``
       keeps PyTorch's default, or divides the cores among several devices.
       The thread that makes the batches when ``num_workers`` is 1 uses as
       many of its own, up to four, and a loader process uses one.
   * - ``dtype``
     - inherit (``"float32"``)
     - Training precision. ``"bfloat16"`` and ``"float16"`` run the forward
       pass under autocast, and ``"float16"`` also scales the loss.
   * - ``device``
     - inherit (``"cuda"``)
     - The kind of device to train on.
   * - ``devices``
     - 1
     - The number of devices to train on, or ``-1`` for every visible one. See
       `Training on several devices`_.
   * - ``verbose``
     - inherit (``false``)
     - Print the settings of the run and a row of the log for each epoch.
   * - ``progress_bar``
     - ``null``
     - With ``verbose``, whether to draw a progress bar with the latest
       validation Pearsons. ``null`` draws it only in a terminal or a Jupyter
       kernel. Set ``false`` for several runs that share a terminal, which
       overwrite each other's bars.
   * - ``resume``
     - ``false``
     - Write ``{name}.resume.ckpt`` after every epoch, and continue from it if
       it exists. See :ref:`resuming a fit <resuming-a-fit>`.
   * - ``random_state``
     - inherit (0)
     - See :ref:`what a seed fixes <reproducibility>`.
   * - ``name``, ``sequences``, ``loci``, ``negatives``, ``signals``,
       ``controls``, ``exclusion_lists``, ``in_window``, ``out_window``,
       ``compile``, ``compile_mode``
     - inherit
     - The same as at the top level.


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
     - ``"deep_lift_shap"``, against dinucleotide-shuffled references, or
       ``"saturation_mutagenesis"``. Both write arrays of the same shape.
   * - ``output``
     - ``"logcounts"``
     - What to attribute: the log-counts, the profile (``"profile"``), or the
       negative entropy of the profile (``"negative_entropy"``).
       ``"counts"``, the former name of ``"logcounts"``, is deprecated:
       it warns and will be removed in cherimoya 0.7.0.
   * - ``group``
     - 0
     - Index of the signal group to attribute. ``null`` attributes every group
       at once, which DeepLIFT/SHAP cannot do for ``"logcounts"`` on a model
       with several groups, since it attributes a single output.
   * - ``chroms``
     - training + validation chroms
     - The chromosomes whose loci are attributed.
   * - ``attr_window``
     - 400
     - Width of the slice at the center of each locus that is written to
       ``ohe_filename`` and ``attr_filename``. Saturation mutagenesis edits
       only this slice, so its cost is proportional to it. DeepLIFT/SHAP
       attributes the whole ``in_window`` and keeps the slice.
   * - ``batch_size``
     - 64
     - For DeepLIFT/SHAP, the number of sequence-reference pairs, each run
       forward and backward. The fast path sizes its own batches.
   * - ``n_shuffles``
     - 20
     - DeepLIFT/SHAP: shuffled references per sequence.
   * - ``warning_threshold``
     - 0.001
     - DeepLIFT/SHAP: warn when the attributions of an example miss the change
       in the prediction by more than this.
   * - ``fast``
     - ``true``
     - DeepLIFT/SHAP: whether :func:`cherimoya.deep_lift_shap.deep_lift_shap`
       may use its fast path; see :doc:`tutorials/attribution`. A ``dtype``
       other than ``"float32"`` and saturation mutagenesis use tangermeme's
       functions either way.
   * - ``random_state``
     - inherit (0)
     - DeepLIFT/SHAP: seed of the shuffled references.
   * - ``compile`` / ``compile_mode``
     - ``false`` / inherit (``"max-autotune"``)
     - Whether to compile the model, for saturation mutagenesis only, since the
       hooks of DeepLIFT/SHAP make ``torch.compile`` recompile. It is off
       because compiling added 6-70 s to the first call and did not make the
       step faster.
   * - ``dtype`` / ``device``
     - inherit (``"float32"`` / ``"cuda"``)
     - Precision and device.
   * - ``ohe_filename``
     - inherit (``"attributions.ohe.npz"``)
     - Output: the one-hot encoded slices.
   * - ``attr_filename``
     - inherit (``"attributions.attr.npz"``)
     - Output: the hypothetical attributions of every character at every
       position.
   * - ``idx_filename``
     - inherit (``"attributions.idx.npy"``)
     - Output: a boolean mask of the loci on ``chroms`` that were attributed. A
       locus is left out if its window runs off the chromosome, has an
       unknown character or overlaps an exclusion list.
   * - ``verbose``
     - inherit (``false``)
     - Draw a progress bar.
   * - ``model``, ``sequences``, ``loci``, ``exclusion_lists``, ``in_window``
     - inherit
     - The same as at the top level. ``in_window`` must be that of the
       training.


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
     - Largest p-value of a seqlet.
   * - ``min_seqlet_len`` / ``max_seqlet_len``
     - 4 / 25
     - Shortest and longest seqlet (bp), before the flanks.
   * - ``additional_flanks``
     - 3
     - Bases added to each side of a seqlet.
   * - ``loci`` / ``chroms``
     - inherit
     - Those of the attribute step, which give the seqlets their coordinates.
       It is an error for them to give another number of loci.
   * - ``ohe_filename`` / ``attr_filename`` / ``idx_filename``
     - inherit
     - The files of the attribute step.
   * - ``output_filename``
     - inherit (``"seqlets.bed"``)
     - Output: a BED file of seqlets.
   * - ``verbose``
     - inherit (``false``)
     - Print the number of seqlets.


annotation_parameters
~~~~~~~~~~~~~~~~~~~~~

Settings of tomtom-lite (``ttl``), which matches each seqlet to a motif
database. The step runs only when ``motifs`` is set, here or at the top
level.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``motifs`` / ``sequences``
     - inherit
     - The same as at the top level.
   * - ``seqlet_filename``
     - inherit
     - The BED file of the seqlets step.
   * - ``n_score_bins`` / ``n_median_bins`` / ``n_target_bins`` / ``n_cache``
     - 100 / 1000 / 100 / 250
     - ``-s``, ``-m``, ``-a`` and ``-c`` of ``ttl``.
   * - ``reverse_complement``
     - ``true``
     - Match motifs in both orientations.
   * - ``n_jobs``
     - -1
     - Threads; -1 uses every core.
   * - ``output_filename``
     - inherit (``"seqlets_annotated.bed"``)
     - Output: the seqlets with their matches.


modisco_motifs_parameters / modisco_report_parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Settings of ``modisco motifs`` (the first two) and ``modisco report`` (the
next two). Both sections also take ``verbose``.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``n_seqlets``
     - 100000
     - The most seqlets that TF-MoDISco uses.
   * - ``output_filename``
     - inherit
     - Output: ``{name}_modisco_results.h5``.
   * - ``output_folder``
     - inherit
     - Output: ``{name}_modisco/``.
   * - ``motifs``
     - inherit
     - The motifs that the report compares the patterns with.
   * - ``verbose``
     - inherit
     - Print progress.


marginalize_parameters
~~~~~~~~~~~~~~~~~~~~~~

The step inserts each motif into background sequences and reports how the
predictions change. It runs only when the top-level ``motifs`` is set.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``loci``
     - inherit
     - BED file(s) of the background sequences. In a pipeline these are the
       ``negatives``.
   * - ``chroms``
     - training chroms
     - The chromosomes to take them from.
   * - ``n_loci``
     - 100
     - The number of background sequences for each motif.
   * - ``shuffle``
     - ``false``
     - Draw them at random rather than taking the first ``n_loci``, which reads
       every locus into memory.
   * - ``random_state``
     - inherit (0)
     - Seed of that draw.
   * - ``attributions``
     - ``false``
     - Also attribute the sequences before and after the insertion.
   * - ``minimal``
     - ``true``
     - Report only the differences rather than also the predictions before
       and after.
   * - ``batch_size``
     - inherit (512)
     - Batch size.
   * - ``output_filename``
     - inherit (``"marginalize/"``)
     - Output: a folder with the report, ``marginalization.html``, and its
       images. In a pipeline it is ``{name}_marginalize/``.
   * - ``out_window``
     - inherit (1000)
     - Accepted, and has no effect, as the model sets the width of its output.
   * - ``verbose``
     - inherit (``false``)
     - Draw a progress bar.
   * - ``model``, ``sequences``, ``motifs``, ``exclusion_lists``,
       ``in_window``, ``compile``, ``compile_mode``, ``device``
     - inherit
     - The same as at the top level.


cherimoya fit
-------------

Train a model and evaluate it. The JSON holds the keys of the
``fit_parameters`` table, whose defaults in parentheses are those of this
command. ``name``, ``sequences``, ``loci``, ``negatives`` and ``signals`` are
required, and ``negatives`` can be ``null`` when ``negative_ratio`` is 0.

``fit`` writes these files:

* ``{name}.torch``: the model from the epoch with the highest validation count
  Pearson.
* ``{name}.final.torch``: the model at the end of training.
* ``{name}.log``: one tab-separated row of measures per epoch.
* ``{name}.detailed.log``: the same, with columns for each signal group.
* ``{name}.validation.evaluate.json`` and
  ``{name}.validation.performance.tsv``: the settings and the measures of
  ``{name}.torch`` on the ``validation_chroms``, which chose it.
* ``{name}.test.evaluate.json`` and ``{name}.test.performance.tsv``: the same
  on the ``test_chroms``, which took no part in the choice.
* ``{name}.resume.ckpt``: only with ``resume``, and only while it runs.

Both models hold :doc:`EMA weights <tutorials/save_load>` and load with
:meth:`cherimoya.Cherimoya.load`. The evaluate JSONs can be run again with
``cherimoya evaluate``.

``fit`` stops with an error if the model predicts NaN or infinite counts after
an epoch. ``{name}.torch`` then holds the best epoch before it, if there was
one. If the process receives SIGTERM, as schedulers send at a time limit, it
exits with code 143. With several devices this holds when the first process
alone receives the signal. When the others receive it too, Lightning can hang
until the job is killed.


.. _fit-logs:

The columns of the logs
~~~~~~~~~~~~~~~~~~~~~~~

Validation uses the ``loci`` and all of the ``negatives`` on the
``validation_chroms``, and the EMA weights. Every measure is a mean over the
signal groups, to which each group contributes one number however many
channels it has.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Column
     - Meaning
   * - ``Epoch``, ``Iteration``
     - The epoch, and the optimizer steps so far.
   * - ``Training Time``, ``Validation Time``
     - Seconds.
   * - ``Training MNLL``, ``Training Count MSE``
     - The profile and count losses, before weighting, averaged over the
       batches of the epoch and over the devices. They are measured with the
       live weights as those change, so they differ a little from the
       validation losses even on data the model fits well.
   * - ``Validation MNLL``, ``Validation Profile Pearson``
     - The profile loss and the Pearson correlation of the profiles, on the
       peaks.
   * - ``Validation Count Pearson``, ``Validation Count MSE``
     - The Pearson correlation and squared error of the log-counts, on the
       peaks. The first chooses the checkpoint and drives early stopping.
   * - ``Validation Count Pearson (Peaks+Negatives)``,
       ``Validation Count MSE (Peaks+Negatives)``
     - The same on the peaks and negatives together.
   * - ``Validation AUROC``, ``Validation AUPRC``
     - How well the predicted log-counts separate the peaks from the
       negatives. The AUPRC depends on the ratio of peaks to negatives.
   * - ``Saved?``
     - Whether this epoch became ``{name}.torch``.

The four columns before ``Saved?`` are empty without negatives on the
validation chromosomes. ``{name}.detailed.log`` adds the columns
``ProfilePearson_g{i}``, ``CountPearson_g{i}``, ``AUROC_g{i}`` and
``AUPRC_g{i}`` for each signal group ``i``.


.. _resuming-a-fit:

Resuming a fit
~~~~~~~~~~~~~~

To make a run restartable, set ``"resume": true`` in the ``fit`` JSON
before it starts (``fit_parameters.resume`` for ``pipeline``). After a
crash, run the same command again:

.. code-block:: bash

	cherimoya fit -p fit.json     # the node dies partway through training
	cherimoya fit -p fit.json     # continues from the last finished epoch

``fit`` then rewrites ``{name}.resume.ckpt`` at the end of every epoch and
removes it when the run finishes. The file holds the live and EMA weights, the
state of the optimizers, the schedules and early stopping, the log and the
sampler's seed. If it exists when ``fit`` starts, training continues from the
end of that epoch, and an epoch that was in progress is repeated from its
start. So is the last epoch when the run died while writing its final
checkpoints, because no file is written after the epoch that ends a run.

The learning rates, schedule lengths, batch size, ``max_epochs``, precision,
model architecture and data sizes must be those of the run that wrote the
file; ``fit`` stops and names the ones that differ. To start over instead,
delete the file. It is not a model, and ``Cherimoya.load`` does not read it. A
run started without ``resume`` cannot be continued.

On a CPU with one, two or four devices, a resumed run finishes with the weights
of one that did not die. On a GPU, which does not repeat a run exactly even
without a restart, it differs from an uninterrupted run by about as much as two
uninterrupted runs differ from each other; this was checked on one and on four
GPUs. On more than two devices, ``resume`` also keeps DDP from regrouping its
gradient buckets after the first step, because the averaged gradients depend on
the grouping and a restarted run would take its first step on a different one.
This costs a pass over the autograd graph each step: 0 to 2% of the step time
on four GPUs for a CATv1-size model (128 filters), and less than the run-to-run
noise for a BATv1-size one (32 filters).

A run can be resumed on a different number of devices than wrote the file. It
then ends nearer to the run on the original number than to one on the new
number, but is identical to neither.


.. _cli-several-devices:

Training on several devices
~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``devices`` other than 1, training uses DDP. ``batch_size`` is the global
batch, and each device takes an equal contiguous slice of it, so each step sees
the examples that one device would. A trailing partial batch is dropped, on one
device or several. Validation is split across the devices without padding, and
the measures are computed over the whole validation set.

* **Which GPUs.** ``devices: N`` trains on the first ``N`` GPUs that are
  visible to the process. Choose them with ``CUDA_VISIBLE_DEVICES``, as in
  ``CUDA_VISIBLE_DEVICES=2,3 cherimoya fit -p my_run.fit.json`` with
  ``devices: 2``.
* **Memory.** Each GPU holds ``batch_size / devices`` examples, so the global
  batch can grow with the number of GPUs. Every process loads the whole
  training and validation set into host memory and has ``num_workers`` workers
  and ``num_threads`` threads of its own. ``signal_dtype`` lowers the memory of
  each copy.
* **The schedule.** A step is one global batch, so ``max_epochs``,
  ``min_total_steps`` and the warmup mean the same on any number of devices.
* **The numbers.** Each GPU runs a smaller batch than one GPU would, which
  changes which kernels run at TF32 and bf16 precision; see
  :ref:`what a seed fixes <reproducibility>`.

Lightning starts the other processes by running the current command again, so
everything in ``cherimoya fit`` before training runs once per process. Only the
first prints, writes files and runs the evaluations. In ``cherimoya
pipeline``, the fit then runs as a separate ``cherimoya fit`` process, so that
it is the fit that is run again. With a ``random_state`` of ``null``, every
process uses the seed that the first drew.

Training on several GPUs needs a terminal or a batch script. Lightning refuses
the ``ddp`` strategy inside a Jupyter notebook, so
:func:`cherimoya.training.fit` with more than one device raises there.

**Under SLURM**, Lightning takes the processes from SLURM instead of starting
them itself. Request one task per GPU on a single node, and launch ``cherimoya
fit``, not ``cherimoya pipeline``, with ``srun``, since every task runs the
whole command::

   #SBATCH --nodes=1
   #SBATCH --gres=gpu:4
   #SBATCH --ntasks-per-node=4

   srun cherimoya fit -p my_run.fit.json    # with "devices": 4

Lightning raises an error when ``--ntasks-per-node`` differs from ``devices``.
``srun`` starts every process at once, so with a ``random_state`` of ``null``
each derives the same seed from ``SLURM_JOB_ID`` and ``SLURM_STEP_ID``.


.. _cli-evaluate:

cherimoya evaluate
------------------

Compare a model's predictions with measured signal.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Description
   * - ``model``
     - ``null``
     - A saved ``.torch`` model; required.
   * - ``sequences``
     - ``null``
     - Reference genome FASTA; required.
   * - ``loci``
     - ``null``
     - BED file(s) of the loci to evaluate; required.
   * - ``signals``
     - ``null``
     - The bigWig or figwig files to compare with, grouped as in the training;
       required.
   * - ``controls``
     - ``null``
     - The control files, as in the training. Without them, a model that takes
       controls is given zeros.
   * - ``negatives``
     - may be left out
     - BED file(s) of negatives, for the measures that use them.
   * - ``chroms``
     - chr8, chr20
     - The chromosomes to evaluate.
   * - ``in_window`` / ``out_window``
     - 2114 / 1000
     - The windows of the training. Others are an error.
   * - ``summits``
     - ``false``
     - Center the loci on the summit column, as in ``fit``. Negatives are
       centered on their middle either way.
   * - ``reverse_complement_average``
     - ``false``
     - Average the predictions for both strands.
   * - ``exclusion_lists``
     - ``null``
     - List of BED files of regions to leave out.
   * - ``signal_dtype`` / ``control_dtype``
     - ``"auto"`` / ``"auto"``
     - As for ``fit``.
   * - ``batch_size``
     - 512
     - Batch size.
   * - ``device`` / ``dtype``
     - ``"cuda"`` / ``"float32"``
     - Device and precision.
   * - ``compile`` / ``compile_mode``
     - ``true`` / ``"max-autotune"``
     - As for the pipeline.
   * - ``performance_filename``
     - ``"performance.tsv"``
     - The file to write.
   * - ``verbose``
     - ``false``
     - Draw a progress bar and print the measures.
   * - ``skip``
     - ``false``
     - Do nothing.

The file has a header and one row per signal group, in the order of the
model's ``signal_groups``, without a column that names the group. When no
locus is on ``chroms``, ``evaluate`` prints a message and writes no file.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Columns
     - Meaning
   * - ``profile_mnll``, ``profile_jsd``, ``profile_pearson``,
       ``profile_spearman``
     - Measures of the profile, averaged over the ``loci`` and the channels of
       the group. ``profile_jsd`` is ``nan`` if a locus has no signal in a
       channel.
   * - ``count_pearson``, ``count_spearman``, ``count_mse``
     - Measures of the log-counts over the ``loci``.
   * - ``all_count_pearson``, ``all_count_spearman``, ``all_count_mse``
     - The same over the loci and negatives together.
   * - ``auroc``, ``auprc``
     - How well the predicted log-counts separate the loci from the negatives.

The last five are ``nan`` without negatives.
:func:`cherimoya.performance.calculate_performance_measures` computes the
others from Python.


cherimoya attribute
-------------------

Attribute a model's predictions to the characters of each locus. The JSON holds
the keys of the ``attribute_parameters`` table; ``model``, ``sequences`` and
``loci`` are required. See :doc:`tutorials/attribution`.


cherimoya seqlets
-----------------

Call seqlets, the short stretches with high attributions, in the files of
``attribute``. The JSON holds the keys of the ``seqlet_parameters`` table;
``loci`` and the three input files are required.

The BED file has the genomic coordinates of the seqlets, all of which lie in the
slice of each locus that ``attribute`` wrote. The loci that ``attribute`` left
out are marked in its index file, so ``seqlets`` takes no ``exclusion_lists``.


cherimoya marginalize
---------------------

Predict the effect of inserting each motif of a database into background
sequences. The JSON holds the keys of the ``marginalize_parameters`` table;
``model``, ``sequences``, ``motifs`` and ``loci`` are required.


cherimoya negatives
-------------------

Sample regions of the genome that match the GC content of a set of peaks.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Flag
     - Type
     - Description
   * - ``-i, --peaks``
     - path (required)
     - BED file of peaks.
   * - ``-f, --fasta``
     - path (required)
     - Reference genome FASTA.
   * - ``-o, --output``
     - path (required)
     - The BED file to write.
   * - ``-b, --bigwig``
     - path
     - A bigWig of the signal, to leave out regions with too much of it.
   * - ``-a, --beta``
     - float
     - With ``--bigwig``, a multiplier on the 1st percentile of the peaks'
       counts, which gives the most counts a negative can have. Default 0.5.
   * - ``-l, --bin_width``
     - float
     - Width of the bins of GC content to match. Default 0.02.
   * - ``-n, --max_n_perc``
     - float
     - Largest fraction of ``N`` in a region. Default 0.1.
   * - ``-w, --in_window``
     - int
     - Width over which the GC content is calculated. Default 2114.
   * - ``-x, --out_window``
     - int
     - Width over which the signal of ``--bigwig`` is summed. Default 1000.
   * - ``--random_state``
     - int
     - Seed for choosing among the regions that match. Default 0.
   * - ``-v, --verbose``
     - flag
     - Print progress.


cherimoya detect-shift
----------------------

Measure the read shift a BAM or fragment file already carries, from the
base composition around plus-strand read starts and minus-strand read ends
on one chromosome, and print the result as JSON on standard output.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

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


.. _cli-install-skill:

cherimoya install-skill
-----------------------

Install the bundled skill for `Claude Code
<https://claude.com/claude-code>`_, which teaches the assistant to choose
settings for an assay, run these commands and interpret what they write, and
to ask when an input is ambiguous. Restart Claude Code, or reload its skills,
to use it.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Flag
     - Type
     - Description
   * - ``-d, --directory``
     - path
     - The skills directory, in which ``cherimoya/`` is made. Default
       ``~/.claude/skills``.
   * - ``--symlink``
     - flag
     - Link to the packaged skill instead of copying it, so that it changes
       with the package. The link breaks if the package moves.
   * - ``-f, --force``
     - flag
     - Overwrite a skill that is already there.
