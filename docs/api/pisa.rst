cherimoya.pisa
==============

.. module:: cherimoya.pisa

PISA attributions of a Cherimoya model's profile logits: for every output
position of one profile channel, the DeepLIFT/SHAP attributions of the
logit there to every input nucleotide. :doc:`../tutorials/attribution` explains
when the fast path runs and how close it is.


pisa
----

.. autofunction:: pisa

It takes the model itself and the profile channel to attribute::

    from cherimoya import Cherimoya
    from cherimoya.pisa import pisa

    model = Cherimoya.load("model.torch", compile=False)
    X_attr = pisa(model, X, channel=0, random_state=0)

``X_attr[i, j]`` holds the attributions of sequence ``i`` for the logit
at output position ``j``, which is input position ``j + model.trimming``.
The result holds ``out_length * 4 * length`` values per sequence: 34 MB in
float32 for a 2,114 bp input and the default trimming of a 9-layer model.
