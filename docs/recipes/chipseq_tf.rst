Recipe: TF ChIP-seq
===================

Trains a stranded model of a transcription factor ChIP-seq with input controls. The
reads of the two strands pile up on either side of a binding site, so the + and -
strands are two output tracks.


Generate the pipeline JSON
--------------------------

You need the aligned reads of the ChIP and of its input control, a genome FASTA, and
optionally peaks and a motif database in MEME format:

.. code-block:: bash

   cherimoya pipeline-json \
       -s hg38.fa \
       -i ctcf_rep1.bam -i ctcf_rep2.bam \
       -c input_rep1.bam -c input_rep2.bam \
       -m JASPAR_2024.meme \
       -n ctcf \
       -o ctcf.pipeline.json

* Several ``-i`` files are replicates of one experiment and are merged, and so are
  several ``-c`` files.
* Add ``-p ctcf_peaks.narrowPeak`` if you have peaks. Otherwise MACS3 calls them, with
  the controls.
* Leave ``-c`` out without a control.
* Add ``-pe`` for paired-end reads.
* The reads need no shift, and the tracks are stranded without a flag.


Run the pipeline
----------------

.. code-block:: bash

   cherimoya pipeline -p ctcf.pipeline.json

:doc:`../tutorials/cli_pipeline` lists the steps and their outputs. What is particular
to this recipe is that the ChIP and the control each become a pair of bigWigs
(``ctcf.+.bw`` and ``ctcf.-.bw``, ``ctcf.control.+.bw`` and ``ctcf.control.-.bw``), and
that the model has one stranded signal group (``signal_groups=[2]``) and two control
tracks.

Look at ``count_pearson`` in ``ctcf.test.performance.tsv`` first (see :ref:`how to read
it <metrics>`), and then at the motifs in ``ctcf_modisco/``, where the motif of the
factor should be among the patterns with the most seqlets.


Common overrides
----------------

Edit these in the JSON before running it. Every setting is in :doc:`../cli`.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key path
     - Default
     - When to change
   * - ``fit_parameters.n_filters``
     - 128
     - 64 for faster experiments, 192 for very complex assays.
   * - ``fit_parameters.n_layers``
     - 9
     - Fewer shrink the receptive field (see :doc:`../architecture`), and the
       trimming with it, so ``in_window`` or ``out_window`` has to change too.
   * - ``fit_parameters.max_epochs``
     - 20
     - Raise it if the validation count Pearson still climbs at the last epoch. For a
       quick test, lower it and ``min_total_steps``, which raises it otherwise.
   * - ``preprocessing_parameters.callpeaks_q``
     - 0.05
     - 0.1 for experiments with few peaks, 0.01 for only the most confident ones.

For another genome than the human one, see :ref:`these keys <non-hg38>`.
