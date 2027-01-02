Variant Effect Prediction
=========================

The predicted effect of a variant is the difference between the predictions for
the sequence with the alternate allele and the one with the reference allele. This
page covers scoring the variants of a VCF, comparing sequences of your own, and the
effects of whole motifs. For every substitution in a region, see
:ref:`saturation mutagenesis <saturation-mutagenesis>`.


Scoring the variants of a VCF (Python)
--------------------------------------

:func:`cherimoya.variant_effect.variant_effect` takes the model itself, a VCF
or a DataFrame with the columns ``CHROM``, ``POS``, ``REF`` and ``ALT``, and a
genome, and returns the change in the predicted log-counts for every alternate
allele:

.. code-block:: python

   from cherimoya import Cherimoya
   from cherimoya.variant_effect import variant_effect

   model = Cherimoya.load("my_model.torch", device="cuda")
   effects, variants = variant_effect(model, "variants.vcf", "hg38.fa")

``variants`` has a row for each effect. Alleles that cannot be scored, such as
those whose ``REF`` does not match the genome or deletions as long as the
model's output, are dropped with a warning.

**Insertions and deletions.** The alternate sequence is the same stretch of the
genome with ``ALT`` in place of ``REF``, so an insertion makes it longer than
the reference sequence and a deletion makes it shorter.
``tangermeme.io.extract_variants`` keeps the two at one length instead, by
moving the right end of the alternate sequence. The change in a prediction then
also includes the bases that enter or leave there. The two definitions agree on
substitutions.

**The fast path.** Predicting both alleles of every variant repeats most of the
work when many variants lie close together. On a GPU, for at least 12,288
variants, the function can take a fast path instead. It runs the model on long
stretches of the reference that the variants share, and for each variant
computes only the positions it reaches, 521 to each side for a 9-layer model.
Each block also normalizes over the whole sequence, so a variant changes every
other position too, through a mean and a variance. That part is estimated from
the changes in those two numbers, with a linear regression that is fitted for
the model on 2,048 of the variants, scored exactly.

The fast path is an approximation. On an H200, with three trained 128-filter
ATAC-seq models and 453,748 variants of chromosome 22, 14 for each 1,001 bp on
average, both paths were compared with the models in float64 on 4,096 variants.
The table gives the relative L2 distance between the effects:

.. list-table::
   :header-rows: 1

   * - path
     - substitutions
     - insertions and deletions
     - time per variant
   * - fast path
     - 0.07 to 0.13
     - 0.08 to 0.15
     - 7 to 8 µs
   * - exact path
     - 0.003
     - 0.004 to 0.005
     - 48 µs

Over 164 trained 128-filter models, picked at random from an atlas of DNase-seq
and ATAC-seq models, the fast path's distance from the exact path on 12,000
variants of chromosome 21 had a median of 0.10 and a maximum of 0.19. For
insertions and deletions alone the maximum was 0.24. Large effects tend to come
out smaller: the slope of the fast path's effects on the exact path's, over the
1% largest, was 0.98 in the median model and 0.91 in the lowest.

The time is for the whole call, with the default ``batch_size``. The exact path
takes about 40 µs at 512. The gain is smaller for fewer variants and for variants
that lie further apart, so both paths are timed on a sample and the faster one is
used. The error of the fast path is then measured on 1,024 variants that are scored
exactly. When it is above 0.25, a ``RuntimeWarning`` says so and the exact path is
used.

``fast=False`` always takes the exact path. Use it, or score the strongest variants
again with it, when the exact value of an effect matters.

**The exact path** predicts the log-counts for both alleles of every variant. On a
GPU with Triton it has kernels that take sequences of any length, so insertions and
deletions cost the same as substitutions. They multiply in float16, and are closer to
the model in float64 than its own predictions on a GPU, which multiply in bfloat16.
They run for a model with float32 parameters, no hooks or replaced modules, a power of
two of at least 16 filters and a multiple of 32 hidden units (``expansion *
n_filters``). Other models make the predictions themselves.


Comparing two sequences (Python)
--------------------------------

For the effect on the profile, or for sequences that do not come from a genome,
predict both:

.. code-block:: python

   from tangermeme.ersatz import substitute
   from tangermeme.predict import predict

   # X_ref: (N, 4, 2114) one-hot sequences.
   X_alt = substitute(X_ref, "TGACTCA", start=1000)

   y_profile_ref, y_counts_ref = predict(model, X_ref, batch_size=64, device="cuda")
   y_profile_alt, y_counts_alt = predict(model, X_alt, batch_size=64, device="cuda")

   delta_counts = y_counts_alt - y_counts_ref

Wrap a model that takes control tracks in :class:`~cherimoya.ControlWrapper` first.
``tangermeme.ersatz`` also has ``insert``, ``delete`` and ``multisubstitute``, and
``tangermeme.variant_effect`` functions that make the edit and both predictions.


.. _marginalization:

Motif marginalization (CLI)
---------------------------

``cherimoya marginalize`` inserts each motif of a MEME file into the center of
background sequences and reports the average change in the predicted profile and
counts:

.. code-block:: bash

   cherimoya marginalize -p marginalize_params.json

.. code-block:: json

   {
       "model": "my_model.torch",
       "sequences": "hg38.fa",
       "loci": "negatives.bed",
       "motifs": "JASPAR_2024.meme",
       "output_filename": "my_marginalize/"
   }

It writes an HTML report, ``marginalization.html``, and its images to
``output_filename``. ``cherimoya pipeline`` runs this step at its end when it is given
``motifs``. In Python, ``tangermeme.marginalize.marginalize`` does the same for one
motif.
