cherimoya.io
============

.. module:: cherimoya.io

Loading of the training data, and the samplers. :func:`PeakGenerator` reads the
files and returns a ``DataLoader``. :func:`cherimoya.training.fit` takes the
dataset inside it, ``PeakGenerator(...).dataset``.


PeakGenerator
-------------

.. autofunction:: PeakGenerator


Signal group helpers
--------------------

.. autofunction:: normalize_signal_groups

.. autofunction:: channel_permutation_from_groups


PeakNegativeSampler
-------------------

.. autoclass:: PeakNegativeSampler
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Constructor

   .. automethod:: __init__

An index can be an ``(epoch, index)`` pair, as :class:`ShardedEpochSampler`
yields, and the example is then a function of the seed and that pair. With a bare
index, the sampler moves to the next epoch whenever an index is smaller than the
one before it, which is right for going through the dataset in order but not for
other orders. In a training loop of your own, give the ``DataLoader`` a
:class:`ShardedEpochSampler` and call its ``set_epoch`` before each epoch.


ShardedEpochSampler
-------------------

.. autoclass:: ShardedEpochSampler
   :members: set_epoch
   :show-inheritance:

:class:`cherimoya.training.CherimoyaModule` builds its training loader with this
sampler, on one device or several.
