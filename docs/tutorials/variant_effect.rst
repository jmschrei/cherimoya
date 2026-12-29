Variant Effect Prediction
=========================

Cherimoya predicts a base-pair-resolution profile and total counts
from sequence alone, so quantifying the predicted effect of a variant
reduces to running the model on the reference and alternate sequences
and comparing the outputs. This page documents the common patterns,
both from the CLI and from Python.


Saturation mutagenesis (CLI)
----------------------------

The simplest *exhaustive* variant scan is the ``attribute`` subcommand
with ``"algorithm": "saturation_mutagenesis"``, which performs in-silico
saturation mutagenesis over the central 400 bp of each input sequence —
every possible single-nucleotide substitution, scored by its effect on
the predicted log counts (or profile). The subcommand's default
algorithm is DeepLIFT/SHAP, so the key has to be set:

.. code-block:: bash

   cherimoya attribute -p attribute_params.json

Example JSON:

.. code-block:: json

   {
       "model": "my_model.torch",
       "sequences": "hg38.fa",
       "loci": "peaks.narrowPeak",
       "chroms": ["chr2", "chr4", "chr5"],
       "algorithm": "saturation_mutagenesis",
       "output": "logcounts",
       "batch_size": 512,
       "device": "cuda",
       "ohe_filename": "attributions.ohe.npz",
       "attr_filename": "attributions.attr.npz",
       "idx_filename": "attributions.idx.npy"
   }

``output`` can be ``"logcounts"`` (recommended for most analyses) or
``"profile"``. The output array has shape ``(n_examples, 4, 400)`` and
contains hypothetical importance scores per base per channel —
equivalent to the predicted delta when substituting that nucleotide at
that position.

This is the CLI equivalent of running ``tangermeme.saturation_mutagenesis``
on each locus.


Single-prediction inference (Python)
------------------------------------

For a one-off prediction at a single sequence (e.g. ref vs alt), use
``tangermeme.predict.predict``:

.. code-block:: python

   import torch
   from cherimoya import Cherimoya
   from tangermeme.predict import predict

   model = Cherimoya.load("my_model.torch", device="cuda")
   model.eval()

   # X_ref, X_alt: (N, 4, 2114) one-hot tensors.
   y_profile_ref, y_counts_ref = predict(model, X_ref, batch_size=64, device="cuda")
   y_profile_alt, y_counts_alt = predict(model, X_alt, batch_size=64, device="cuda")

   delta_counts = y_counts_alt - y_counts_ref


Exhaustive ISM (Python)
-----------------------

For an in-silico saturation mutagenesis sweep over a region, use
:func:`cherimoya.saturation_mutagenesis.saturation_mutagenesis`:

.. code-block:: python

   import torch
   from cherimoya import Cherimoya
   from cherimoya.saturation_mutagenesis import saturation_mutagenesis

   model = Cherimoya.load("my_model.torch", device="cuda")

   mid = X.shape[-1] // 2
   X_attr = saturation_mutagenesis(
       model, X,
       output="logcounts",
       device="cuda",
       hypothetical=True,
       start=mid - 200, end=mid + 200,
   )

It takes a fast path by default; see :doc:`attribution`. The ``attribute``
CLI subcommand calls tangermeme's ``saturation_mutagenesis``, which is what
``fast=False`` runs.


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

The time is for the whole call, including reading and checking the variants, with
the default ``batch_size``. The exact path takes about 40 µs at 512. The
fewer variants there are, and the further apart, the smaller the gain. Both
paths are timed on a sample, and the faster one is used. The fast path's error
is then measured on 1,024 variants that are scored exactly, and when it is above
0.25, a ``RuntimeWarning`` says so and the exact path is used. ``fast=False``
always takes the exact path. Use it, or score the strongest variants again with
it, when the exact value of an effect matters.

**The exact path.** It predicts the log-counts for both alleles of every
variant. On a GPU with Triton, for a model with float32 parameters, no replaced
modules and a power of two of at least 16 filters, it does so in kernels that
take sequences of any length, so insertions and deletions cost the same as
substitutions. They multiply in float16, and are closer to the model in float64
than its own predictions on a GPU, which multiply in bfloat16. Other models are
run as they are.


Variant effect helpers (Python)
-------------------------------

For the effect on the profile, or on sequences that do not come from a genome,
``tangermeme.variant_effect``
provides ``substitution_effect``, ``deletion_effect`` and
``insertion_effect``, and ``tangermeme.marginalize`` provides
``marginalize`` — each of which wraps the ref/alt forward-pair pattern
in a helper that handles batching and padding. See the tangermeme documentation for signatures.

For ad-hoc substitutions or insertions where you want full control,
``tangermeme.ersatz`` provides ``substitute``, ``insert``, ``delete``,
``multisubstitute``, and ``dinucleotide_shuffle`` operations on one-hot
encoded tensors. The typical pattern is:

.. code-block:: python

   from tangermeme.ersatz import substitute
   from tangermeme.predict import predict

   X_alt = substitute(X_ref, "<alt sequence>", start=position)
   y_alt = predict(model, X_alt, batch_size=64, device="cuda")


Motif marginalization (CLI)
---------------------------

To quantify the average causal effect of *inserting* a known motif
into negative backgrounds, use the ``marginalize`` subcommand. This
inserts each motif from a MEME file at the center of negative loci
and reports the predicted change in profile and counts:

.. code-block:: bash

   cherimoya marginalize -p marginalize_params.json

Output goes into a report directory containing per-motif CSVs and an
HTML summary. The marginalize step is run automatically at the end of
``cherimoya pipeline`` when a motif database is provided to
``pipeline-json``.
