cherimoya.deep_lift_shap
========================

.. module:: cherimoya.deep_lift_shap

DeepLIFT/SHAP attributions of a Cherimoya model. :doc:`../tutorials/attribution`
explains when the fast path runs and how close it is.


deep_lift_shap
--------------

.. autofunction:: deep_lift_shap

It takes the model itself and the output to attribute::

    from cherimoya import Cherimoya
    from cherimoya.deep_lift_shap import deep_lift_shap

    model = Cherimoya.load("model.torch", compile=False)
    X_attr = deep_lift_shap(model, X, output="logcounts", group=0,
        random_state=0)

Load a model with ``compile=False`` to attribute it, here and with
:func:`cherimoya.pisa.pisa`. DeepLIFT replaces gradients with backward hooks,
which ``torch.compile`` cannot trace, so a compiled model is slower.


attribution_ops
---------------

.. autofunction:: attribution_ops

This is for calling tangermeme's functions on a Cherimoya model.
``tangermeme.deep_lift_shap.deep_lift_shap`` applies a rule to each type of
module it knows and treats every other as linear. The normalization inside
:class:`~cherimoya.cheri.FusedDilatedConvNorm` is not linear, so without its rule
the attributions need not sum to the change in the prediction. Tangermeme has
rules for the nonlinear layers of the wrappers. The functions of this package and
``cherimoya attribute`` register the rule themselves, and saturation mutagenesis
needs none.

.. code-block:: python

    from tangermeme.deep_lift_shap import deep_lift_shap

    from cherimoya import Cherimoya
    from cherimoya import ControlWrapper
    from cherimoya import ProfileWrapper
    from cherimoya.deep_lift_shap import attribution_ops

    model = Cherimoya.load("model.torch", compile=False)
    X_attr = deep_lift_shap(ProfileWrapper(ControlWrapper(model)), X,
        references=references, additional_nonlinear_ops=attribution_ops())


conv_norm_op
------------

.. autofunction:: conv_norm_op
