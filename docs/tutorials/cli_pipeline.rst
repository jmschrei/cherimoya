CLI Pipeline Walkthrough
========================

``cherimoya pipeline`` takes aligned reads and a reference genome through peak
calling, training, attribution, seqlet calling, motif discovery and motif
marginalization. This page explains the steps and the files they write. Every
flag, key and default is in :doc:`../cli`, and the settings for an assay are in
the recipes for :doc:`TF ChIP-seq <../recipes/chipseq_tf>`,
:doc:`ATAC-seq <../recipes/atacseq>` and :doc:`DNase-seq <../recipes/dnaseq>`.

.. image:: ../../imgs/pipeline.png
   :align: center
   :width: 70%
   :alt: Cherimoya end-to-end pipeline

|


Prerequisites
-------------

- Cherimoya installed (see :doc:`../installation`) and an NVIDIA GPU.
- A reference genome FASTA file (e.g. ``hg38.fa``).
- One or more signal files: BAM, SAM or fragment files, or bigWigs. With
  bigWigs you also need the peaks, since MACS3 calls peaks from reads.
- Optional: BED files of peaks and of GC-matched negative regions. The
  pipeline makes those you do not give.
- Optional: a motif database in MEME format, for annotating seqlets, for the
  TF-MoDISco report and for marginalization.

A BAM file can also be streamed from a URL; see
:ref:`what can be remote <cli-conventions>`.


Two-step workflow
-----------------

Step 1: generate a pipeline JSON
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For stranded ChIP-seq with input controls, where the replicates are merged:

.. code-block:: bash

   cherimoya pipeline-json \
       -s hg38.fa -p peaks.narrowPeak \
       -i chip_rep1.bam -i chip_rep2.bam \
       -c input_control_rep1.bam -c input_control_rep2.bam \
       -m JASPAR_2024.meme -n my_experiment -o pipeline.json

For unstranded paired-end ATAC-seq whose reads have not been shifted:

.. code-block:: bash

   cherimoya pipeline-json \
       -s hg38.fa -p peaks.narrowPeak \
       -i atac.bam -m JASPAR_2024.meme \
       -n atac_experiment -o pipeline.json \
       -ps 4 -ns -4 -u -pe

The JSON has every setting of the pipeline, with its default.

Step 2: edit and run
~~~~~~~~~~~~~~~~~~~~

Change any setting in the JSON, such as the width of the model or the
chromosomes to train on, then run it. With ``"dry_run": true`` the pipeline
checks the inputs and writes the settings of each step without running
anything.

.. code-block:: bash

   cherimoya pipeline -p pipeline.json

The steps, in order:

1. **Peak calling** with MACS3, unless ``loci`` is given.
2. **Conversion of reads** to bigWigs with ``figwig bam2bw``, unless the
   signals are bigWigs already.
3. **Sampling of GC-matched negatives**, unless ``negatives`` is given.
4. **Training**, and evaluation of the best checkpoint on the validation and
   test chromosomes, unless ``model`` is given.
5. **Attribution** of the predicted log-counts at each peak with DeepLIFT/SHAP,
   of which the central 400 bp are saved.
6. **Seqlet calling**, which finds the short stretches with high attributions.
7. **Seqlet annotation** with tomtom-lite, if ``motifs`` is given.
8. **Motif discovery** with TF-MoDISco, and its report.
9. **Marginalization**, which inserts each motif into the negatives and
   measures the change in the predictions, if ``motifs`` is given.


Running individual steps
------------------------

The pipeline writes the settings of the steps that are Cherimoya's own as JSON
files, with which each can be run again, after a change if you like:

.. code-block:: bash

   cherimoya fit -p my_experiment.fit.json
   cherimoya evaluate -p my_experiment.test.evaluate.json
   cherimoya attribute -p my_experiment.attribute.json
   cherimoya seqlets -p my_experiment.seqlets.json
   cherimoya marginalize -p my_experiment.marginalize.json


About figwig bam2bw
-------------------

``figwig bam2bw`` counts the reads or fragments of BAM, SAM and fragment files
at each base, with an optional shift per strand, and writes one bigWig, or one
per strand. It is a command of the `figwig
<https://github.com/jmschrei/figwig>`_ package, which is installed with
Cherimoya. You can also `run it yourself
<https://figwig.readthedocs.io/en/latest/bam2bw.html>`_ and give the pipeline
the bigWigs, which a model of several experiments needs; see
:doc:`../multi_task`.


Calling negatives independently
-------------------------------

``cherimoya negatives`` samples GC-matched negatives without the rest of the
pipeline. With a bigWig it also leaves out regions with much signal, which the
pipeline does not do:

.. code-block:: bash

   cherimoya negatives \
       -i peaks.narrowPeak \
       -f hg38.fa \
       -b signal.bw \
       -o negatives.bed


.. _non-hg38:

Running on a non-hg38 reference
-------------------------------

The defaults assume the human genome. For another one, set these keys in the
pipeline JSON:

* ``fit_parameters.training_chroms``, ``validation_chroms`` and
  ``test_chroms``: three lists that share no chromosome. Two validation
  chromosomes are enough, and ``test_chroms`` can be ``null``.
* ``attribute_parameters.chroms``: the chromosomes to attribute, which the
  seqlet step then uses too, or ``null`` for all of them.
* ``marginalize_parameters.chroms``: the chromosomes the background sequences
  come from, or ``null`` for all of them. A generated JSON does not list this
  key.
* ``preprocessing_parameters.callpeaks_gsize``: the effective genome size for
  MACS3, ``"mm"`` for mouse, ``"ce"`` for *C. elegans*, ``"dm"`` for fly, or a
  number.

Leave scaffolds and alternate haplotypes out of the lists.


.. _pipeline-outputs:

Outputs
-------

Every name starts with ``{name}``, the ``-n`` of step 1, which can include a
folder.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - File
     - Contents
   * - ``{name}_peaks.narrowPeak``
     - Peaks called by MACS3, next to its other files.
   * - ``{name}.+.bw`` / ``{name}.-.bw``, or ``{name}.bw``
     - The signal, per strand or unstranded.
   * - ``{name}.control.+.bw`` / ``{name}.control.-.bw``, or
       ``{name}.control.bw``
     - The controls, in the same way.
   * - ``{name}.negatives.bed``
     - The negatives.
   * - ``{name}.torch``
     - The model from the epoch with the best validation count Pearson, which
       the later steps use.
   * - ``{name}.final.torch``
     - The model at the end of training.
   * - ``{name}.log`` / ``{name}.detailed.log``
     - Measures for each epoch, and for each signal group; see
       :ref:`their columns <fit-logs>`.
   * - ``{name}.validation.performance.tsv`` /
       ``{name}.test.performance.tsv``
     - Measures of ``{name}.torch`` on the validation and the test chromosomes;
       see :ref:`their columns <cli-evaluate>`. The validation chromosomes
       chose the model, so report the test ones.
   * - ``{name}.resume.ckpt``
     - Only while a fit with ``resume`` runs; see
       :ref:`resuming a fit <resuming-a-fit>`.
   * - ``{name}.attributions.ohe.npz`` / ``{name}.attributions.attr.npz``
     - The one-hot encoded sequences and their hypothetical attributions, over
       the central 400 bp of each locus.
   * - ``{name}.attributions.idxs.npy``
     - Which loci were attributed. Those with an unknown character or an
       excluded region in their window are left out.
   * - ``{name}.seqlets.bed`` / ``{name}.seqlets_annotated.bed``
     - Seqlets in genomic coordinates, and with the motif each matches.
   * - ``{name}.motif_seqlet_count.tsv``
     - The number of seqlets per motif.
   * - ``{name}_modisco_results.h5`` / ``{name}_modisco/``
     - The patterns TF-MoDISco found, and its HTML report.
   * - ``{name}_marginalize/``
     - The marginalization report, ``marginalization.html``, and its images.
   * - ``{name}.{fit,attribute,seqlets,marginalize}.json``,
       ``{name}.{validation,test}.evaluate.json``
     - The settings of each step.
