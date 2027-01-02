Adapting Cherimoya
==================

This page is for researchers who want to change the model or its training: what to
change where, what the fast paths need of a changed model, and how to test a change.

First check that a setting does not already do it. :class:`~cherimoya.Cherimoya` has
arguments for the width, the depth and the output tracks. :func:`cherimoya.training.fit`
passes the arguments it does not name to :class:`~cherimoya.training.CherimoyaModule`,
which has the learning rates, weight decays, warmup, decay, fixed loss weights and the
decay of the EMA.

The names that begin with an underscore below are private and can change between
versions, except ``_mixture_loss``, so pin the version of Cherimoya that a project uses.

The examples run in order on a CPU in seconds, with a tiny model and random data:

.. code-block:: python

   import torch

   from cherimoya import Cherimoya
   from cherimoya.training import CherimoyaModule, fit

   class RandomData(torch.utils.data.Dataset):
       """Random sequences and counts, in place of a real training set."""

       def __init__(self, n):
           idxs = torch.randint(4, (n, 300))
           self.X = torch.nn.functional.one_hot(idxs, 4).transpose(1, 2).float()
           self.y = torch.poisson(torch.ones(n, 1, 194))

       def __len__(self):
           return len(self.X)

       def __getitem__(self, idx):
           if isinstance(idx, tuple):   # training gives (epoch, index)
               idx = idx[1]
           return self.X[idx], self.y[idx], 1

   data, valid = RandomData(32), RandomData(8)
   tiny = dict(n_filters=16, n_layers=3, compile=False)

``fit`` takes any dataset like this one, with items ``(X, y, label)`` or, for a model with
control tracks, ``(X, X_ctl, y, label)``. The label is 1 for a peak and 0 for a negative.


What to change where
--------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - To change
     - Do this
   * - The learning rates, the schedule, the EMA
     - Give ``fit`` the argument of :class:`~cherimoya.training.CherimoyaModule`.
   * - The balance of the two losses
     - ``fit(..., loss_weights=(w0, w1))``.
   * - Which layers train
     - Set ``requires_grad = False`` on the others before ``fit``.
   * - The blocks
     - Subclass :class:`~cherimoya.Cherimoya` and replace ``self.blocks``.
   * - The heads
     - Subclass :class:`~cherimoya.Cherimoya` and extend ``forward``.
   * - How the losses are combined, or the optimizers
     - Subclass :class:`~cherimoya.training.CherimoyaModule` and train with a
       ``lightning.Trainer``.
   * - Anything else about training
     - Write a loop of your own.


The blocks
----------

``self.blocks`` is a list of modules that each take and return a tensor of shape
``(batch, length, channels)``. Replace it after the constructor of the base class has
run:

.. code-block:: python

   class ConvBlock(torch.nn.Module):
       def __init__(self, n_filters, dilation):
           super().__init__()
           self.conv = torch.nn.Conv1d(n_filters, n_filters, 3, padding=dilation,
               dilation=dilation)
           self.linear = torch.nn.Linear(n_filters, n_filters)

       def forward(self, X):
           X_conv = self.conv(X.transpose(1, 2)).transpose(1, 2)
           return X + self.linear(torch.relu(X_conv))

   class ConvCherimoya(Cherimoya):
       def __init__(self, *args, **kwargs):
           super().__init__(*args, **kwargs)
           self.blocks = torch.nn.ModuleList([
               ConvBlock(self.n_filters, 2 ** i) for i in range(self.n_layers)])

   model = ConvCherimoya(name="conv", **tiny)
   fit(model, data, valid.X, valid.y, max_epochs=1, batch_size=8, accelerator="cpu")

``trimming``, the number of positions cut from each end of the output, defaults to ``46 +
sum(2 ** i for i in range(n_layers))``, one less than the reach of the stem, the default
blocks and the profile head to each side. Give it to the constructor when your blocks reach further or
less far, and change ``out_window`` of the data to match.

For a small change, replace a layer inside each :class:`~cherimoya.CheriBlock` instead, such
as ``block.activation = torch.nn.ReLU()``. The block then calls its layers one by one,
because its kernels for a GPU are only for the original ones.


The heads
---------

``forward`` has to return the profile logits, ``(batch, sum(signal_groups),
out_window)``, and the log-counts, ``(batch, len(signal_groups))``, since the losses, the
measures and the analysis functions expect them. Within that, change what you like. This
model adds a small network on the average of the last block's output to the log-counts:

.. code-block:: python

   class CountHead(Cherimoya):
       def __init__(self, *args, head_width=8, **kwargs):
           super().__init__(*args, **kwargs)
           self.head_width = head_width
           self.count_mlp = torch.nn.Sequential(
               torch.nn.Linear(self.n_filters, head_width),
               torch.nn.GELU(),
               torch.nn.Linear(head_width, self.n_groups))

       def _init_kwargs(self):
           return {**super()._init_kwargs(), "head_width": self.head_width}

       def forward(self, X, X_ctl=None):
           features = {}
           hook = self.blocks[-1].register_forward_hook(
               lambda module, args, output: features.update(X=output))
           try:
               y_profile, y_counts = super().forward(X, X_ctl)
           finally:
               hook.remove()

           return y_profile, y_counts + self.count_mlp(features["X"].mean(dim=1))

   model = CountHead(name="count_head", head_width=4, **tiny)
   fit(model, data, valid.X, valid.y, max_epochs=1, batch_size=8, accelerator="cpu")

   model = CountHead.load("count_head.torch", compile=False)

``_init_kwargs`` returns the arguments that ``save`` writes to the file and ``load`` gives
to the constructor. Without the override the file would not have ``head_width``. Load the
file with the subclass: ``Cherimoya.load`` does not know its layers.

Use this one with ``compile=False``, since ``torch.compile`` does not check for hooks that
were added after it compiled the model. To compile a changed model, override
``_forward_impl``, the function that is compiled, instead of ``forward``.


The optimizers
--------------

Training puts every parameter in one of three optimizers, by its name and shape:

* **Muon**: the two-dimensional parameters with ``weight`` in their names, except the count
  head, ``linear.weight``, and those with ``conv_weight`` in them.
* **SGD**: the loss weights ``lw0`` and ``lw1``.
* **AdamW**: all the others.

The matrices of a new layer therefore go to Muon. ``_split_parameters`` shows the result:

.. code-block:: python

   from cherimoya.training import _split_parameters

   names = {id(p): name for name, p in model.named_parameters()}
   muon, adam, lw = _split_parameters(model)
   print([names[id(p)] for p in muon])

A model needs at least one parameter for Muon, or ``fit`` raises a ``ValueError``.


The loss and the training module
--------------------------------

:class:`~cherimoya.training.CherimoyaModule` is a ``LightningModule``. Override ``_loss`` to
combine the losses in another way. It gets the profile and the count loss of each signal
group. ``training_step`` reads the gradient of ``lw0``, so a loss that does not use the
learned weights has to freeze them first:

.. code-block:: python

   import lightning

   class SumModule(CherimoyaModule):
       def _loss(self, y, profile_loss, count_loss):
           return (0.01 * profile_loss + count_loss).sum()

   model = Cherimoya(name="sum", **tiny)
   model.lw0.requires_grad = False
   model.lw1.requires_grad = False

   module = SumModule(model, data, valid.X, valid.y, batch_size=8)
   trainer = lightning.Trainer(max_epochs=1, accelerator="cpu", inference_mode=False,
       use_distributed_sampler=False, num_sanity_val_steps=0, logger=False,
       enable_checkpointing=False, enable_model_summary=False,
       enable_progress_bar=False)
   trainer.fit(module)

   model.save("sum.torch")

``fit`` always trains with ``CherimoyaModule`` itself, so a subclass needs a ``Trainer`` of
your own. Keep ``inference_mode=False``, ``use_distributed_sampler=False`` and
``num_sanity_val_steps=0``, which ``fit`` sets too. This run leaves the EMA weights of the
last epoch in the model. To keep the best epoch, set ``enable_checkpointing=True`` and add
Lightning's ``ModelCheckpoint`` with ``monitor="valid_count_pearson"`` and ``mode="max"``. Its
files are Lightning's, which ``Cherimoya.load`` does not read, but they hold the model in
Cherimoya's format too:

.. code-block:: python

   from lightning.pytorch.callbacks import ModelCheckpoint

   model = Cherimoya(name="best", **tiny)
   model.lw0.requires_grad = False
   model.lw1.requires_grad = False

   best = ModelCheckpoint(monitor="valid_count_pearson", mode="max", dirpath="best")
   trainer = lightning.Trainer(max_epochs=2, accelerator="cpu", inference_mode=False,
       use_distributed_sampler=False, num_sanity_val_steps=0, logger=False,
       callbacks=[best], enable_model_summary=False, enable_progress_bar=False)
   trainer.fit(SumModule(model, data, valid.X, valid.y, batch_size=8))

   checkpoint = torch.load(best.best_model_path, weights_only=False)
   torch.save(checkpoint["cherimoya"], "best.torch")
   model = Cherimoya.load("best.torch", compile=False)

To change the optimizers, override ``configure_optimizers``. It has to return a list of three
optimizers and a list of their three schedulers, since ``training_step`` steps each of them.


A loop of your own
------------------

The model is an ordinary ``torch.nn.Module``, so any PyTorch loop trains it:

.. code-block:: python

   from cherimoya import EMA
   from cherimoya.losses import _mixture_loss

   model = Cherimoya(name="loop", **tiny)
   ema = EMA(model, decay=0.99)
   optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
   loader = torch.utils.data.DataLoader(data, batch_size=8, shuffle=True)

   for X, y, labels in loader:
       y_profile, y_counts = model(X)
       profile_loss, count_loss = _mixture_loss(y, y_profile, y_counts,
           signal_groups=model.signal_groups)
       loss = (0.01 * profile_loss + count_loss).sum()

       optimizer.zero_grad()
       loss.backward()
       optimizer.step()
       ema.update(model)

   ema.apply_shadow(model)   # the EMA weights, for evaluating and saving
   model.eval()
   model.save("loop.torch")

A :class:`~cherimoya.io.PeakNegativeSampler` has a new draw of examples for each epoch.
Read it through :class:`cherimoya.io.ShardedEpochSampler`, and call ``set_epoch`` on that
before each epoch, instead of ``shuffle=True``. Its sequences are int8 and its signals can
be of any dtype, so convert both with ``.float()``.


Starting from a trained model
-----------------------------

To train a model with other output tracks from the weights of an existing one, load the
parameters whose shapes agree:

.. code-block:: python

   trained = Cherimoya.load("loop.torch", compile=False)
   model = Cherimoya(name="new", signal_groups=[1, 1], **tiny)

   shapes = {key: value.shape for key, value in model.state_dict().items()}
   state = {key: value for key, value in trained.state_dict().items()
       if value.shape == shapes.get(key)}
   print(model.load_state_dict(state, strict=False).missing_keys)

   two_tracks = RandomData(32)
   two_tracks.y = two_tracks.y.repeat(1, 2, 1)

   for p in model.blocks.parameters():
       p.requires_grad = False       # optional: train only the stem and the heads

   fit(model, two_tracks, valid.X, valid.y.repeat(1, 2, 1), max_epochs=1, batch_size=8,
       accelerator="cpu")


What the fast paths need
------------------------

Much of the speed comes from code that is written for the layers of ``Cherimoya``, and
that is used only where it applies. The table says what each needs of the model, and what a
model without it gets. The first three and the one of ``variant_effect`` also need an NVIDIA
GPU and Triton.
:ref:`forward-paths` describes the paths of the model itself.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Fast path
     - What it needs
     - Otherwise
   * - Training a ``CheriBlock``
     - An Ampere GPU or newer, training mode with gradients, the original layers in the
       block, no hooks on them, 16 to 256 filters and an ``expansion`` of 1 to 4.
     - The layers run one by one, which takes more memory.
   * - Predicting with a ``CheriBlock``
     - No gradients, the original layers in the block, no hooks on them, at least 16
       filters, and ``expansion * n_filters`` a multiple of 16.
     - The layers run one by one.
   * - The stem and the profile head
     - Plain ``Conv1d`` layers with a bias, an odd width and ``padding=width // 2`` (not
       ``padding='same'``), a tanh GELU, no hooks on them or on the last
       block, and at most 13 output tracks.
     - The layers run one by one.
   * - Predicting on the CPU
     - No gradients, float32, every block a ``CheriBlock`` with its original layers, no
       hooks, and ``_forward_impl`` not overridden.
     - The layers run one by one.
   * - :func:`~cherimoya.deep_lift_shap.deep_lift_shap` and :func:`~cherimoya.pisa.pisa`
     - ``Cherimoya`` or a subclass in float32, without hooks. The first sequences are also
       computed the usual way and compared.
     - The usual computation, with a ``RuntimeWarning`` if the comparison failed.
   * - :func:`~cherimoya.saturation_mutagenesis.saturation_mutagenesis`
     - ``Cherimoya`` itself, not a subclass, in float32, with its original layers and no
       hooks.
     - A prediction for every mutated sequence, without a warning.
   * - :func:`~cherimoya.variant_effect.variant_effect`
     - As for saturation mutagenesis, with a power of two of at least 16 filters, and
       ``expansion * n_filters`` a multiple of 32.
     - Predictions of both alleles by the model, without a warning.

The original layers of a block are those of the same kind as ``CheriBlock`` builds: tanh
GELU, linear layers without a bias, and the convolution with the dilation of the block. Their
weights can have other values. A ``residual_scale`` that is a tensor, such as a learned one,
counts as a changed layer.

A changed model thus gives its own results, with one exception: a subclass whose
attributions are within 1% of those of its layers without your change, in relative L2
distance on the first sequences. The comparison of DeepLIFT/SHAP and PISA lets that
difference through. Use ``fast=False`` with a subclass that overrides ``forward``.

**DeepLIFT** also needs a rule for each new kind of nonlinear layer. ``tangermeme`` has
rules for the common activations of ``torch.nn``, which it finds by the type of the
module, so use modules and not functions such as ``torch.relu`` in a model that you want to
attribute. For a layer of your own, ``integrated_gradients_op`` makes a rule. Call the
functions of ``tangermeme`` with it and :func:`~cherimoya.deep_lift_shap.attribution_ops`,
since those of ``cherimoya`` take no rules:

.. code-block:: python

   from tangermeme.deep_lift_shap import deep_lift_shap, integrated_gradients_op

   from cherimoya import LogCountWrapper
   from cherimoya.deep_lift_shap import attribution_ops

   class Bent(torch.nn.Module):
       def forward(self, X):
           return (torch.sqrt(X ** 2 + 1) - 1) / 2 + X

   class BentBlock(ConvBlock):
       def __init__(self, n_filters, dilation):
           super().__init__(n_filters, dilation)
           self.activation = Bent()

       def forward(self, X):
           X_conv = self.conv(X.transpose(1, 2)).transpose(1, 2)
           return X + self.linear(self.activation(X_conv))

   model = Cherimoya(name="bent", **tiny)
   model.blocks = torch.nn.ModuleList([BentBlock(16, 2 ** i) for i in range(3)])

   X_attr = deep_lift_shap(LogCountWrapper(model.eval()), valid.X[:2], n_shuffles=2,
       device="cpu", additional_nonlinear_ops={**attribution_ops(),
           Bent: integrated_gradients_op()})

A layer without a rule is treated as if it were linear, and ``tangermeme`` warns when the
attributions then do not add up to the change in the prediction.


Testing a change
----------------

These checks find most mistakes, and each takes seconds with a tiny model:

.. code-block:: python

   model = ConvCherimoya(name="check", **tiny)
   X = valid.X

   # The same predictions in training and evaluation mode.
   y_train = model.train()(X)
   y_eval = model.eval()(X)
   for a, b in zip(y_train, y_eval):
       torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)

   # The same predictions with and without gradients.
   with torch.no_grad():
       for a, b in zip(y_eval, model(X)):
           torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)

   # The same predictions after saving and loading.
   model.save("check.torch")
   loaded = ConvCherimoya.load("check.torch", compile=False).eval()
   for a, b in zip(y_eval, loaded(X)):
       torch.testing.assert_close(a, b)

   # Every parameter gets a gradient.
   y_profile, y_counts = model(X)
   (y_profile.square().sum() + y_counts.sum()).backward()
   print([name for name, p in model.named_parameters() if p.grad is None])

The last line prints the loss weights ``lw0`` and ``lw1``, which are only used by the
loss. Layers with dropout differ between the two modes, so leave out the first check for
them.

Then:

* Repeat these checks on a GPU, where other code computes the predictions. The second one
  checks that the prediction kernels compute what your model does. The kernels round differently,
  so allow a larger difference there, relative to the size of the outputs.
* Compare ``fast=False`` with the default for the analysis functions that you use.
* Train on a real dataset with and without the change, with several values of
  ``random_state``, before concluding that it helps.

For a change to Cherimoya itself, :doc:`development` describes the test suite.
