Quickstart
==========

One example for each interface. The walkthroughs are
:doc:`tutorials/cli_pipeline` and :doc:`tutorials/python_api`, and
:doc:`glossary` defines the terms.


From an experiment to motifs
----------------------------

You need a genome FASTA file, the aligned reads (BAM) of one experiment, and a
machine with an NVIDIA GPU. A file of known motifs in MEME format, such as
JASPAR's, is optional and lets the pipeline name the motifs it finds. The
flags depend on the assay:

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Assay
     - Flags of ``pipeline-json``
     - Recipe
   * - TF ChIP-seq
     - ``-c input_control.bam`` if you have a control
     - :doc:`recipes/chipseq_tf`
   * - ATAC-seq
     - ``-u -pe -ps 4 -ns -4`` for paired-end reads that have not been shifted
     - :doc:`recipes/atacseq`
   * - DNase-seq
     - ``-u``, and a shift that depends on how the reads were processed
     - :doc:`recipes/dnaseq`
   * - Two conditions
     - One model for each
     - :doc:`recipes/differential`

For ChIP-seq with a control:

.. code-block:: bash

   cherimoya pipeline-json \
       -s hg38.fa -i chip.bam -c input_control.bam \
       -m JASPAR_2024.meme -n my_experiment -o pipeline.json

   cherimoya pipeline -p pipeline.json

The first command writes every setting to a JSON file that you can edit. The
second calls peaks, samples background regions, trains and evaluates a model,
and finds the motifs the model learned. If you already have peaks, give them
with ``-p peaks.narrowPeak``. The default chromosomes are those of the human
genome; see :ref:`other genomes <non-hg38>`.

The files to look at first:

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - File
     - What it is for
   * - ``my_experiment.test.performance.tsv``
     - Whether the model is any good. ``count_pearson`` is the correlation
       between predicted and measured signal over peaks on chromosomes the
       model never saw. :ref:`How to read it <metrics>`.
   * - ``my_experiment_modisco/``
     - An HTML report of the motifs the model learned.
   * - ``my_experiment_marginalize/``
     - An HTML report of how the predictions respond to each known motif. Needs
       ``-m``.
   * - ``my_experiment.seqlets_annotated.bed``
     - The stretches of each peak that matter to the model, with the known
       motif that each resembles. Needs ``-m``.
   * - ``my_experiment.torch``
     - The model, for scoring variants or new sequences from Python.

:ref:`Every output <pipeline-outputs>` is listed in the walkthrough.


From Python
-----------

.. code-block:: python

   import torch
   from cherimoya import Cherimoya

   model = Cherimoya(n_filters=128, n_layers=9).cuda()
   X = torch.randn(2, 4, 2114, device="cuda")
   with torch.no_grad():
       y_profile, y_counts = model(X)

   print(y_profile.shape)   # torch.Size([2, 1, 1000])
   print(y_counts.shape)    # torch.Size([2, 1])

The default ``signal_groups=[1]`` is a single unstranded track, as for ATAC-seq.
A stranded experiment is one group of two channels, whose strands share a count
prediction, and ``[1, 2]`` is one of each. See :doc:`multi_task`.

.. code-block:: python

   model = Cherimoya(n_filters=128, n_layers=9, signal_groups=[2]).cuda()
   with torch.no_grad():
       y_profile, y_counts = model(X)

   print(y_profile.shape)   # torch.Size([2, 2, 1000]), one channel per strand
   print(y_counts.shape)    # torch.Size([2, 1]), one shared count

``tangermeme.utils.one_hot_encode`` makes ``X`` from a string, and
``tangermeme.io.extract_loci`` from a FASTA and a BED file. Both give integers, so
call the model on ``X.float()``.
