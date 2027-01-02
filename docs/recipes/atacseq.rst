Recipe: ATAC-seq
================

Trains an unstranded model of paired-end ATAC-seq, whose reads are shifted by +4 / −4 bp.


About the +4 / −4 shift
-----------------------

Tn5 cuts the two strands a few bases apart, so the ends of the reads on the two strands
lie to either side of the center of an insertion. Shifting + strand reads by +4 bp and -
strand reads by -4 bp puts them on the same base. This idea was introduced with the
ChromBPNet model.

The shifts default to 0, so give them here, unless the reads in the file have been
shifted already. This reports which shift a file carries (see :doc:`../cli`):

.. code-block:: bash

   cherimoya detect-shift -i atac.bam -s hg38.fa

For a verdict of ``+4/-4``, leave out ``-ps`` and ``-ns``. For ``+4/-5``, the strands are
still a base apart: use ``-ps 0 -ns 1``.


Generate the pipeline JSON
--------------------------

For a paired-end BAM that has not been shifted:

.. code-block:: bash

   cherimoya pipeline-json \
       -s hg38.fa \
       -i atac.bam \
       -m JASPAR_2024.meme \
       -n atac_experiment \
       -o atac.pipeline.json \
       -ps 4 -ns -4 -u -pe

* ``-ps 4 -ns -4``: the shift of the + and - strand reads.
* ``-u``: one unstranded track.
* ``-pe``: MACS3 reads the file as paired-end. Leave it out for single-end reads.
* Add ``-p peaks.narrowPeak`` if you have peaks.

For a fragment file (BED or TSV), such as Cell Ranger writes, use ``-f`` in place of
``-pe``, and check with ``detect-shift`` whether it has been shifted.


Run the pipeline
----------------

.. code-block:: bash

   cherimoya pipeline -p atac.pipeline.json

:doc:`../tutorials/cli_pipeline` lists the steps and their outputs. The signal is one
bigWig, ``atac_experiment.bw``, and the model has one unstranded signal group
(``signal_groups=[1]``) and no control tracks. Look at ``count_pearson`` in
``atac_experiment.test.performance.tsv`` first (see :ref:`how to read it <metrics>`).


Notes
-----

* The heights of ATAC-seq peaks vary more than those of a TF ChIP-seq. The most extreme
  peaks are left out of the training; see
  :doc:`the filter for outliers <../multi_task>`.
* ``fit_parameters.max_jitter`` shifts the peaks by up to 500 bp in training, which suits
  the wide peaks of ATAC-seq. The loader reads the wider window that this needs, so a
  shift never leaves part of the input or output empty.
