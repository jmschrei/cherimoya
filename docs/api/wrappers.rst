cherimoya.wrappers
==================

.. module:: cherimoya.wrappers

Modules around a :class:`~cherimoya.Cherimoya` that return a single tensor from
its ``(profile, log-count)`` output, as attribution and design tools expect, and
:class:`ControlWrapper`, which gives zeros to a model that takes control tracks.
All five can be imported from ``cherimoya``.

Put :class:`ControlWrapper` inside the others for a model with control tracks,
as in ``LogCountWrapper(ControlWrapper(model))``. It does nothing for a model
without them. ``group`` is an index into ``model.signal_groups``, which selects
one experiment of a :doc:`multi-task model <../multi_task>`.


ControlWrapper
--------------

.. autoclass:: ControlWrapper
   :members: forward, signal_groups
   :undoc-members:
   :show-inheritance:

   .. rubric:: Constructor

   .. automethod:: __init__

Returns both outputs of the model, with control tracks of zeros when none are
given. A drop-in port of ``bpnetlite.bpnet.ControlWrapper``.


ProfileWrapper
--------------

.. autoclass:: ProfileWrapper
   :members: forward
   :undoc-members:
   :show-inheritance:

   .. rubric:: Constructor

   .. automethod:: __init__

Returns the mean-centered profile logits weighted by their own softmax and
summed, which is one number per example for the shape of the profile. A drop-in
port of ``bpnetlite.bpnet.ProfileWrapper``. Without a ``group``, one softmax spans
the channels of every group.


NegativeEntropyWrapper
----------------------

.. autoclass:: NegativeEntropyWrapper
   :members: forward
   :undoc-members:
   :show-inheritance:

   .. rubric:: Constructor

   .. automethod:: __init__

Returns ``sum(p * log(p))`` of the softmax ``p`` of the profile logits. It is
zero for a profile with all of its mass at one position and ``-log(n)`` for a
uniform one over ``n`` positions, so its attributions show what makes the
predicted profile peaked.


LogCountWrapper
---------------

.. autoclass:: LogCountWrapper
   :members: forward
   :undoc-members:
   :show-inheritance:

   .. rubric:: Constructor

   .. automethod:: __init__

Returns the log-counts, ``(batch_size, n_groups)``, or ``(batch_size, 1)`` with a
``group``. Give a ``group`` for a model with several, because tangermeme's
``deep_lift_shap`` attributes the first of several outputs, and its
``saturation_mutagenesis`` their average.


ExpectedCountsWrapper
---------------------

.. autoclass:: ExpectedCountsWrapper
   :members: forward
   :undoc-members:
   :show-inheritance:

   .. rubric:: Constructor

   .. automethod:: __init__

Returns the expected number of reads at each position. The softmax over the
channels and positions of each group is multiplied by ``expm1`` of the group's
log-count, so the values of a group, over both strands of a pair, sum to its
predicted count.
