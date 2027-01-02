Recipe: Differential / Conditional Analysis
===========================================

Compares two or more conditions, such as treated and control, or knockout and wildtype, by
training one model for each and comparing their predictions on the same loci. For a single
condition, use the recipe of its assay (:doc:`chipseq_tf`, :doc:`atacseq` or
:doc:`dnaseq`).


Step 1: train one model per condition
-------------------------------------

Make a pipeline JSON for each condition as in the recipe of the assay, and run both. For
example, for ChIP-seq:

.. code-block:: bash

   cherimoya pipeline-json \
       -s hg38.fa \
       -i condA_rep1.bam -i condA_rep2.bam \
       -c condA_input.bam \
       -m JASPAR_2024.meme -n condA -o condA.pipeline.json

   cherimoya pipeline-json \
       -s hg38.fa \
       -i condB_rep1.bam -i condB_rep2.bam \
       -c condB_input.bam \
       -m JASPAR_2024.meme -n condB -o condB.pipeline.json

   cherimoya pipeline -p condA.pipeline.json
   cherimoya pipeline -p condB.pipeline.json

Keep the training, validation and test chromosomes the same in both, as the defaults are.
Otherwise there are loci that one model was trained on and the other was not.


Step 2: choose the loci
-----------------------

* The **union** of the peaks of both conditions has the gains and the losses, and also the
  weakest peaks.
* The **intersection** has only the loci that are peaks in both, and so misses the largest
  differences.
* An **annotation**, such as promoters, does not depend on the peak calls.

The union, with ``bedtools``:

.. code-block:: bash

   cat condA_peaks.narrowPeak condB_peaks.narrowPeak | \
       sort -k1,1 -k2,2n | \
       bedtools merge -i - > shared_loci.bed


Step 3: compare the predictions
-------------------------------

.. code-block:: python

   from cherimoya import Cherimoya, ControlWrapper
   from tangermeme.io import extract_loci
   from tangermeme.predict import predict

   # ControlWrapper gives a model that was trained with controls control tracks of zeros.
   model_A = ControlWrapper(Cherimoya.load("condA.torch", device="cuda")).eval()
   model_B = ControlWrapper(Cherimoya.load("condB.torch", device="cuda")).eval()

   X = extract_loci(
       sequences="hg38.fa",
       loci="shared_loci.bed",
       chroms=["chr8", "chr20"],     # chromosomes that neither model was trained on
       in_window=2114,
       ignore=list('QWERYUIOPSDFHJKLZXVBNM'),
   )

   _, y_counts_A = predict(model_A, X, batch_size=64, device="cuda")
   _, y_counts_B = predict(model_B, X, batch_size=64, device="cuda")

   delta_log_counts = y_counts_B - y_counts_A
   delta_log_counts = delta_log_counts - delta_log_counts.median(dim=0).values

.. important::

   A model predicts the number of reads in its own experiment, so the difference also has
   the difference in sequencing depth and in the fraction of reads in peaks. The last line
   subtracts the median over the loci, which assumes that most of them do not change. If
   they do, estimate the offset from loci that you expect to be constant.

Loci with a large positive value are predicted to have more signal in condition B. To judge
how large is large, train two models on separate replicates of one condition and compute the
same difference between them.


Step 4: compare the motifs
--------------------------

Run ``cherimoya marginalize`` with each model on the same background sequences and motifs,
with two JSONs that differ only in ``model`` and ``output_filename``:

.. code-block:: bash

   cherimoya marginalize -p marginalize_A.json
   cherimoya marginalize -p marginalize_B.json

A motif whose insertion changes the predicted counts in one model and not in the other is a
candidate for causing the difference. See :ref:`marginalization`. The attributions and the
TF-MoDISco report of each pipeline show the motifs in the peaks of its own condition.


One model for both conditions
-----------------------------

A single model can predict both conditions as separate signal groups, which
:doc:`../multi_task` describes. It trains once, and the two outputs then share every layer
except the heads.
