cherimoya.cherimoya
===================

.. module:: cherimoya.cherimoya

The model, and the average of its weights that training keeps. The blocks are in
:doc:`cheri`.


Cherimoya
---------

.. autoclass:: Cherimoya
   :members: forward, save, load
   :undoc-members:
   :show-inheritance:

   .. rubric:: Constructor

   .. automethod:: __init__


EMA
---

.. autoclass:: EMA
   :members: update, apply_shadow, restore
   :undoc-members:

   .. rubric:: Constructor

   .. automethod:: __init__

Training updates it after every step, puts its weights in the model for
validation (``apply_shadow`` and ``restore``), and saves them. The averages are on
the model's device. They are not in the ``state_dict``, and
:meth:`Cherimoya.save` writes whatever weights the model holds.
