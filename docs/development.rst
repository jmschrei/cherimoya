Development
===========

How the repository is organized, what is public, and how to test a change. To
change a model rather than the package, see :doc:`adapting`.


Repository layout
-----------------

::

   cherimoya/                         # The model, its training and its analysis
   ├── __init__.py                    # The model, its blocks, EMA and the wrappers
   ├── cherimoya.py                   # Cherimoya, EMA, saving and loading
   ├── cheri.py                       # CheriBlock, its kernels, and the choice of path
   ├── _block_kernels.py              # The training function, and the stem and head products
   ├── _conv_norm_kernels.py          # The kernels of the convolution and normalization
   ├── _cpu_inference.py              # Predictions on the CPU
   ├── _autograd.py                   # An error for second derivatives
   ├── training.py                    # fit and CherimoyaModule
   ├── _muon.py                       # Muon in batches
   ├── losses.py                      # The profile and count losses
   ├── performance.py                 # Evaluation measures
   ├── io.py                          # Loading of data, and the samplers
   ├── wrappers.py                    # Models with a single output
   ├── deep_lift_shap.py              # DeepLIFT/SHAP
   ├── _deep_lift_shap_engine.py      # Its fast path
   ├── pisa.py                        # PISA
   ├── _pisa_engine.py                # Its fast path
   ├── saturation_mutagenesis.py      # Saturation mutagenesis
   ├── _saturation_mutagenesis_engine.py  # Its fast path
   ├── variant_effect.py              # Variant effects
   ├── _variant_effect_engine.py      # Its fast path
   ├── _variant_effect_exact.py       # The kernels of its exact path
   ├── _fast_path.py                  # The choice between a fast path and the default
   ├── _attribution_steps.py          # How the DeepLIFT/SHAP and PISA engines run steps
   ├── _standard_model.py             # Whether a model has only Cherimoya's own layers
   └── _utils.py                      # Helpers that several modules share
   cherimoya_cli/                     # The command-line tool
   ├── __init__.py
   ├── __main__.py                    # The subcommands and their flags
   ├── defaults.py                    # The default of every key of every JSON
   ├── utils.py                       # Merging a JSON with the defaults
   ├── _checks.py                     # Checks of the inputs before the work starts
   ├── _data.py                       # Loading of loci and signals
   ├── commands/                      # A file for each subcommand
   └── skills/cherimoya/              # The Claude Code skill
   tests/                             # Tests of the package
   └── commands/                      # Tests of the command-line tool
   docs/                              # This site
   imgs/                              # Figures
   Dockerfile
   pyproject.toml                     # Dependencies and build settings
   uv.lock                            # The versions in the Docker image

``cherimoya_cli`` imports ``cherimoya``, and never the reverse.


Public vs. private API
----------------------

Public is what the API reference of this site documents, under :doc:`api/model`
and the pages after it. Everything else is private and can change in any
version, such as the kernels and every module and name that starts with an
underscore. The exception is :func:`~cherimoya.losses._mixture_loss`, the loss of
the training, which is public and stable in spite of its name.

Two public names look as if they could be private:

* :func:`~cherimoya.deep_lift_shap.attribution_ops` is public because calling
  tangermeme's functions on a Cherimoya model needs it. That it returns a
  dictionary for ``additional_nonlinear_ops`` will not change, but the rules in
  the dictionary can.
* :class:`~cherimoya.cheri.FusedDilatedConvNorm` is public because an
  attribution method that treats the convolution specially has to identify it by
  its type.


Development install
-------------------

.. code-block:: bash

   git clone https://github.com/jmschrei/cherimoya.git
   cd cherimoya
   pip install -e .[docs]
   pip install pytest

To build this site as continuous integration does, with warnings as errors:

.. code-block:: bash

   cd docs
   sphinx-build -W -b html . _build/html

Read the Docs builds it from ``docs/requirements.txt`` alone. ``conf.py`` mocks
the dependencies, so a module that imports a new one needs it added there.


Running the tests
-----------------

.. code-block:: bash

   pytest                                 # everything this machine can run
   pytest -m "not cuda and not triton"    # what needs no GPU
   pytest -m "cuda or triton"             # what needs one
   pytest tests/test_cheri.py -x -q       # one file, up to the first failure

A test file is named after the module or behavior it covers, and
``tests/commands/`` has the tests of the subcommands. Tests marked ``cuda`` need a
GPU, and those marked ``triton`` a GPU and Triton. Both are skipped without them.
``tests/conftest.py`` turns ``torch.compile`` off, because compiling would add
minutes. A change that has to work under ``torch.compile`` therefore needs a
check of its own.


What continuous integration does and does not cover
---------------------------------------------------

Every pull request and every push to ``main`` runs the tests that need no GPU on
Python 3.10 to 3.13, the strict build of this site, and ``ruff`` for syntax
errors, undefined names and broken comparisons.

**No hosted runner has a GPU, so nothing there runs the CUDA or Triton paths**,
including whether the four :ref:`forward paths <forward-paths>` agree. Before
merging anything that touches a kernel, a ``state_dict``, the structure of the
modules or the heads, run both of these on a machine with a GPU:

.. code-block:: bash

   pytest -m "cuda or triton"
   python compat/run.py --a origin/main --b HEAD --preset full

``compat/`` compares the predictions and checkpoints of two versions. It is local
tooling that git ignores; see its README first.


Benchmarking
------------

The times of single blocks in :doc:`benchmarks` come from ``bench_kernels.py``,
a local script that is not tracked in git.


Coding conventions
------------------

* **Tabs, not spaces.**
* **Channels-last** ``(N, L, C)`` inside the backbone. The stem and the heads
  transpose.
* **float32 for the statistics of the normalization**, under autocast too. The
  sums run over every position and channel of an example, more values than a
  16-bit float can add up accurately.
* **Triton autotune keys.** A kernel's keys are the shapes its best
  configuration depends on, so that one configuration is reused for the same
  shapes. A kernel that depends on a new shape needs it in its keys.
* **No biases inside the blocks**; see :doc:`architecture`.
* **Defaults of the commands** go in ``cherimoya_cli/defaults.py``, not in the
  commands.
