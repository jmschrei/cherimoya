Recipe: DNase-seq
=================

Trains an unstranded model of single-end DNase-seq. For ATAC-seq, see :doc:`atacseq`.


Generate the pipeline JSON
--------------------------

.. code-block:: bash

   cherimoya pipeline-json \
       -s hg38.fa \
       -i dnase.bam \
       -m JASPAR_2024.meme \
       -n dnase_experiment \
       -o dnase.pipeline.json \
       -ps 0 -ns 1 -u

* ``-ps 0 -ns 1``: no shift for + strand reads and +1 bp for - strand reads. Use zero for
  both if the reads have been shifted already, which
  ``cherimoya detect-shift -i dnase.bam -s hg38.fa -a dnase`` reports (see
  :doc:`../cli`).
* ``-u``: one unstranded track. Leave it out for a model with a track per strand
  (``signal_groups=[2]``).
* Add ``-pe`` for paired-end reads, and ``-p peaks.narrowPeak`` if you have peaks.


Run the pipeline
----------------

.. code-block:: bash

   cherimoya pipeline -p dnase.pipeline.json

:doc:`../tutorials/cli_pipeline` lists the steps and their outputs. The signal is one
bigWig, ``dnase_experiment.bw``, and the model has one unstranded signal group and no
control tracks. Look at ``count_pearson`` in
``dnase_experiment.test.performance.tsv`` first (see :ref:`how to read it <metrics>`). The
notes of the :doc:`ATAC-seq recipe <atacseq>` apply here too.
