cherimoya.variant_effect
========================

.. module:: cherimoya.variant_effect

The effects of substitutions, insertions and deletions on the log-counts
that a Cherimoya model predicts. The function takes a fast path where it
applies. See :doc:`../tutorials/variant_effect` for how that path works and
how close it is.


variant_effect
--------------

.. autofunction:: variant_effect

It takes the model itself rather than a wrapped one::

    from cherimoya import Cherimoya
    from cherimoya.variant_effect import variant_effect

    model = Cherimoya.load("model.torch")
    effects, variants = variant_effect(model, "variants.vcf", "hg38.fa")
