cherimoya.saturation_mutagenesis
================================

.. module:: cherimoya.saturation_mutagenesis

*In silico* saturation mutagenesis of a Cherimoya model: how much every
single-base substitution of a sequence changes the log-counts, the profile
or the profile's negative entropy. The function takes a fast path where it
applies. See :doc:`../tutorials/attribution` for how that path works and how
close it is.


saturation_mutagenesis
----------------------

.. autofunction:: saturation_mutagenesis

It takes the model itself rather than a wrapped one::

    from cherimoya import Cherimoya
    from cherimoya.saturation_mutagenesis import saturation_mutagenesis

    model = Cherimoya.load("model.torch")
    X_attr = saturation_mutagenesis(model, X, output="logcounts")
