cherimoya.training
==================

.. module:: cherimoya.training

Training a Cherimoya model with PyTorch Lightning. :func:`fit` builds a
``lightning.Trainer`` around a :class:`CherimoyaModule`, trains on one
device or, with DDP, on several, and writes the best and final models and
:ref:`the logs <fit-logs>`, whose names start with ``model.name``.
:doc:`../tutorials/python_api` walks through a training run, and
:doc:`../adapting` shows how to change the loss or the optimizers.


fit
---

.. autofunction:: fit


CherimoyaModule
---------------

.. autoclass:: CherimoyaModule
   :show-inheritance:
