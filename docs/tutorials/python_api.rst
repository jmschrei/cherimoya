Python API Tutorial
===================

How to build a model, train it, make predictions and measure how good they are.
:doc:`attribution` and :doc:`variant_effect` cover what to do with a trained model.


Creating a model
----------------

.. code-block:: python

   from cherimoya import Cherimoya

   model = Cherimoya(
       n_filters=128,             # channels
       n_layers=9,                # number of Cheri Blocks
       signal_groups=[2],         # one stranded (+, -) pair
       n_control_tracks=0,        # number of control tracks
       name="my_model",           # prefix of the files that training writes
       random_state=0,            # seed of the initial weights
   ).cuda()

These are the defaults except for ``signal_groups``, which is ``[1]``, a single
unstranded track, and the last two. :doc:`../multi_task` explains
``signal_groups``, and :class:`~cherimoya.Cherimoya` lists every argument.

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Tensor
     - Shape
     - Description
   * - ``X`` (input)
     - ``(N, 4, in_window)``
     - One-hot encoded DNA, 2114 bp by default.
   * - ``X_ctl`` (input)
     - ``(N, n_control_tracks, in_window)``
     - The control tracks, for a model that has them.
   * - ``y_profile`` (output)
     - ``(N, sum(signal_groups), out_window)``
     - The profile, as logits. ``out_window`` is ``in_window - 2 *
       model.trimming``, 1000 bp by default.
   * - ``y_counts`` (output)
     - ``(N, len(signal_groups))``
     - The log-counts, one for each signal group.


Loading training data
---------------------

:func:`cherimoya.io.PeakGenerator` reads the files and returns a ``DataLoader``.
Training takes the dataset inside it, a
:class:`cherimoya.io.PeakNegativeSampler`, and makes a loader of its own:

.. code-block:: python

   from cherimoya.io import PeakGenerator

   training_data = PeakGenerator(
       peaks="peaks.narrowPeak",
       negatives="negatives.bed",
       sequences="hg38.fa",
       signals=[["signal.+.bw", "signal.-.bw"]],   # one stranded pair
       controls=None,                       # or a list like signals
       chroms=["chr2", "chr4", "chr5"],     # training chromosomes
       in_window=2114,
       out_window=1000,
       max_jitter=500,                      # shift of the peaks, in bp
       negative_ratio=0.25,                 # negatives per peak
       reverse_complement=True,             # augment with reverse complements
       random_state=0,                      # seed of the sampler
       verbose=True,                        # print how many loci were filtered
   ).dataset

An epoch has every peak once, unless a partial last batch is dropped, and
``int(n_peaks * negative_ratio)`` negatives. Which
examples a step sees depends only on ``random_state``, the epoch and the position
in it, so ``num_workers`` does not change them. See
:ref:`what a seed fixes <reproducibility>`.

With many tracks, set ``signal_dtype="uint16"`` for bigWigs of read counts, here
and in ``extract_loci`` below, to halve the memory they take. :doc:`../cli`
describes the setting.


Preparing validation data
-------------------------

The validation data are tensors:

.. code-block:: python

   from tangermeme.io import extract_loci

   X_valid, y_valid = extract_loci(
       sequences="hg38.fa",
       signals=["signal.+.bw", "signal.-.bw"],
       loci="peaks.narrowPeak",
       chroms=["chr8", "chr20"],
       in_window=2114,
       out_window=1000,
       max_jitter=0,
       ignore=list('QWERYUIOPSDFHJKLZXVBNM'),
   )

With ``in_signals``, a list of control tracks, it returns ``X_ctl_valid`` as a third
tensor. To also measure how well the predicted counts separate peaks from negatives,
append the negatives of the same chromosomes, and their controls if there are any, and
label each row:

.. code-block:: python

   import torch

   X_neg, y_neg = extract_loci(
       sequences="hg38.fa",
       signals=["signal.+.bw", "signal.-.bw"],
       loci="negatives.bed",
       chroms=["chr8", "chr20"],
       in_window=2114,
       out_window=1000,
       max_jitter=0,
       ignore=list('QWERYUIOPSDFHJKLZXVBNM'),
   )

   labels_valid = torch.cat([torch.ones(len(X_valid)), torch.zeros(len(X_neg))])
   X_valid = torch.cat([X_valid, X_neg])
   y_valid = torch.cat([y_valid, y_neg])

The other measures and the choice of the checkpoint still use the peaks alone.


Training
--------

:func:`cherimoya.training.fit` trains the model and writes the same models and logs as
:ref:`cherimoya fit <fit-logs>`. It does not run the evaluations.

.. code-block:: python

   from cherimoya.training import fit

   batch_size = 64
   max_epochs = 20
   n_warmup_epochs = 2
   steps_per_epoch = -(-len(training_data) // batch_size)   # ceiling division

   trainer = fit(
       model,
       training_data,
       X_valid,
       y_valid,
       X_ctl_valid=None,            # the controls, for a model that takes them
       labels_valid=labels_valid,   # leave it out without negatives
       max_epochs=max_epochs,
       early_stopping=None,         # or a number of epochs
       dtype='float32',             # or 'bfloat16' or 'float16'
       accelerator='gpu',
       batch_size=batch_size,
       verbose=True,                # print the log
       n_warmup_steps=steps_per_epoch * n_warmup_epochs,
       n_decay_steps=steps_per_epoch * max(1, max_epochs - n_warmup_epochs),
   )

The schedule above is that of ``cherimoya fit``. Without the last two arguments there
is no warmup, and the learning rates decay over the whole run. ``cherimoya fit`` also
raises ``max_epochs`` until the run has ``min_total_steps`` steps, 20,000 by default,
which ``fit`` does not.

Arguments that ``fit`` does not name go to
:class:`~cherimoya.training.CherimoyaModule`, such as the learning rates and
``loss_weights``. ``resume=True`` makes a run that died continue when ``fit`` is called
again; see :ref:`resuming-a-fit`. :doc:`../architecture` describes the loss and the
optimizers, and :doc:`../adapting` how to change them.

Afterwards ``model`` holds the EMA weights of the last epoch, on the CPU, where
Lightning moves it. Load the best model from its file, or move this one back with
``model.cuda()``. The trainer has the results:

.. code-block:: python

   trainer.checkpoint_callback.best_model_score   # best validation count Pearson
   trainer.current_epoch                          # epochs trained
   trainer.callback_metrics                       # the measures of the last epoch


Training on several GPUs
~~~~~~~~~~~~~~~~~~~~~~~~

``devices=4`` trains on the first four visible GPUs, and ``-1`` on every one.
:ref:`Training on several devices <cli-several-devices>` explains how the batch, the
memory and the schedule are divided, and SLURM. Lightning starts the other processes by
running the current command again, so the whole script runs once per GPU:

* **Run it as a script**, not in a Jupyter notebook, where ``fit`` raises an error.
* **Seed the data.** Give :func:`~cherimoya.io.PeakGenerator` an integer
  ``random_state``, so that every process draws the same examples.
* **Write from one process.** ``fit`` writes its files from the first one. Guard what
  the script writes afterwards in the same way:

.. code-block:: python

   trainer = fit(model, training_data, X_valid, y_valid,
       accelerator='gpu', devices=4, batch_size=256)   # plus the schedule above

   if trainer.is_global_zero:
       best = Cherimoya.load(model.name + ".torch", device="cuda")
       # evaluate, plot and write files here


Making predictions
------------------

``tangermeme.predict.predict`` runs a model in batches:

.. code-block:: python

   from tangermeme.predict import predict

   model = Cherimoya.load("my_model.torch", device="cuda").eval()

   y_profile, y_counts = predict(model, X_test, batch_size=64, device='cuda')

For a model with control tracks, add ``args=(X_ctl_test,)``, or wrap the model in
:class:`~cherimoya.ControlWrapper` to use zeros.

Averaging over both strands often improves the predictions. The profile of the reverse
complement has to be reversed along its length and its strands swapped within each
signal group:

.. code-block:: python

   from cherimoya.io import channel_permutation_from_groups

   y_profile_rc, y_counts_rc = predict(model, X_test.flip(1, 2), batch_size=64,
       device='cuda')

   perm = channel_permutation_from_groups(model.signal_groups)
   y_profile = (y_profile + y_profile_rc[:, perm].flip(-1)) / 2
   y_counts = (y_counts + y_counts_rc) / 2


Evaluating performance
----------------------

.. code-block:: python

   from cherimoya.performance import calculate_performance_measures

   measures = calculate_performance_measures(
       y_profile, y_test, y_counts,
       measures=['profile_pearson', 'count_pearson', 'profile_jsd'],
       signal_groups=model.signal_groups,
   )

   for name, values in measures.items():
       print(f"{name}: {values.mean().item():.4f}")

The predictions are the logits and log-counts, and ``y_test`` the measured signal. Without
``measures``, all of them are computed. With ``labels``, 1 for each peak and 0 for each
negative, every measure is over both together and again, as ``within_peak_...``, over the
peaks alone, and the AUROC and AUPRC of the first count output are added. See :doc:`../api/performance`.


.. _metrics:

Interpreting the metrics
~~~~~~~~~~~~~~~~~~~~~~~~

A rough guide for ChIP-seq and ATAC-seq:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Metric
     - Usable
     - Strong
   * - ``count_pearson``
     - ≥ 0.5
     - ≥ 0.7
   * - ``profile_pearson``
     - ≥ 0.3
     - ≥ 0.5
   * - ``profile_jsd``
     - ≤ 0.5
     - ≤ 0.3

* ``count_pearson`` is one correlation over all of the loci. It is higher for a dataset
  whose peaks vary more in height, so do not compare it between datasets. Near zero, it
  usually means a problem with the setup; see :doc:`../troubleshooting`.
* ``profile_pearson`` and ``profile_jsd`` are computed for each locus and averaged. They
  depend on the depth of the experiment, since a profile of few reads is noisy.
* ``profile_mnll`` depends on the number of reads. Compare it only between models of the
  same data.
* ``auprc`` depends on the ratio of peaks to negatives. Compare it only between models
  scored on the same ones.


Saving and loading
------------------

``model.save("my_model.torch")`` and ``Cherimoya.load("my_model.torch")``; see
:doc:`save_load`.
