Development
===========

This page is for contributors and integrators: how the source tree
is organized, how to run the tests, and the conventions the
codebase follows. End users do not need to read this.


Repository layout
-----------------

::

   cherimoya/
   ├── cherimoya/                  # The Python package
   │   ├── __init__.py             # Public API re-exports: Cherimoya, CheriBlock, EMA, the four wrappers
   │   ├── cherimoya.py            # Cherimoya model + EMA wrapper + save/load
   │   ├── training.py             # Lightning training: fit + CherimoyaModule
   │   ├── cheri.py                # CheriBlock + Triton kernels + dispatcher
   │   ├── io.py                   # PeakGenerator + PeakNegativeSampler + ShardedEpochSampler
   │   ├── _utils.py               # Helpers that several modules share
   │   ├── losses.py               # Profile MNLL + log1pMSE mixture loss
   │   ├── wrappers.py             # Control / profile / count output wrappers
   │   ├── deep_lift_shap.py       # deep_lift_shap and the DeepLIFT rules
   │   ├── _deep_lift_shap_engine.py  # The fast DeepLIFT/SHAP path
   │   ├── pisa.py                 # pisa, PISA of the profile logits
   │   ├── _pisa_engine.py         # The fast PISA path
   │   ├── saturation_mutagenesis.py  # Saturation mutagenesis
   │   ├── _saturation_mutagenesis_engine.py  # Its fast path
   │   ├── variant_effect.py       # variant_effect, on the log-counts
   │   ├── _variant_effect_engine.py  # Its fast path
   │   ├── _variant_effect_exact.py  # Its exact path's kernels
   │   ├── _fast_path.py           # Choosing between a fast path and the default
   │   ├── _attribution_steps.py   # How the DeepLIFT/SHAP and PISA engines run steps
   │   ├── _standard_model.py      # Whether a model has only Cherimoya's own layers
   │   └── performance.py          # Evaluation metrics
   ├── cherimoya_cli/              # The CLI entry-point package
   │   ├── __main__.py             # Argparse driver and subcommand registry
   │   ├── defaults.py             # All default JSON parameter dicts
   │   ├── utils.py                # JSON merging and parameter helpers
   │   ├── _data.py                # Loading of loci and signals that the commands share
   │   ├── skills/                 # The bundled Claude Code agent skill
   │   └── commands/               # One file per subcommand
   │       ├── pipeline.py
   │       ├── pipeline_json.py
   │       ├── fit.py
   │       ├── evaluate.py
   │       ├── attribute.py
   │       ├── seqlets.py
   │       ├── marginalize.py
   │       ├── negatives.py
   │       └── install_skill.py
   ├── tests/                      # Pytest suite (see below)
   ├── docs/                       # Sphinx docs (this site)
   ├── imgs/                       # Architecture / pipeline diagrams
   └── pyproject.toml              # Build, deps, and tooling config

Two top-level packages: ``cherimoya`` is the model and data plumbing,
``cherimoya_cli`` is the command-line tool. They are independent —
``cherimoya_cli`` imports ``cherimoya``, never the reverse.


Public vs. private API
----------------------

The convention is the standard Python one: anything prefixed with an
underscore is private, and may change or be removed without notice.
Explicitly:

* **Public** symbols, re-exported from ``cherimoya.__init__``:
  :class:`~cherimoya.Cherimoya`, :class:`~cherimoya.CheriBlock`,
  :class:`~cherimoya.cherimoya.EMA`, and the four model wrappers
  :class:`~cherimoya.wrappers.ControlWrapper`,
  :class:`~cherimoya.wrappers.ProfileWrapper`,
  :class:`~cherimoya.wrappers.LogCountWrapper` and
  :class:`~cherimoya.wrappers.ExpectedCountsWrapper`.
* **Public** module-level symbols:
  :func:`~cherimoya.io.PeakGenerator`,
  :class:`~cherimoya.io.PeakNegativeSampler`,
  :class:`~cherimoya.io.ShardedEpochSampler`,
  :func:`~cherimoya.training.fit`,
  :class:`~cherimoya.training.CherimoyaModule`,
  :func:`~cherimoya.cheri.fused_dilated_conv_norm`,
  :class:`~cherimoya.cheri.FusedDilatedConvNorm`,
  :class:`~cherimoya.cheri.FusedDilatedConvNormFunc`,
  :func:`~cherimoya.performance.calculate_performance_measures` and
  its component metrics, :func:`~cherimoya.deep_lift_shap.deep_lift_shap`,
  :func:`~cherimoya.deep_lift_shap.attribution_ops`,
  :func:`~cherimoya.pisa.pisa`,
  :func:`~cherimoya.saturation_mutagenesis.saturation_mutagenesis`,
  :func:`~cherimoya.variant_effect.variant_effect`,
  :func:`~cherimoya.losses._mixture_loss`
  (despite the underscore — it is the trainer's loss function and
  the API is stable).

  :func:`~cherimoya.deep_lift_shap.attribution_ops` is public because
  every DeepLIFT/SHAP call on a Cherimoya model has to pass it, so the
  documentation tells users to import it from ``cherimoya.deep_lift_shap``.
  Its name, import path, and the fact that it returns a dict suitable
  for ``additional_nonlinear_ops`` are a compatibility surface; which
  rules the dict contains may change as the model does.

  :class:`~cherimoya.cheri.FusedDilatedConvNorm` is public because
  naming the class *is* the interface: an attribution method that wants
  to treat the fused convolution specially has to identify it by type,
  so the name and import path are a compatibility surface even though
  nothing in this package calls the class from outside
  :class:`~cherimoya.CheriBlock`.
  The count head's control-track log has no counterpart class. It is a
  plain ``torch.log`` call, deliberately: its input is the summed control
  tracks, which attribution holds fixed between a sequence and its
  references, so a module there would be a hook point with nothing to
  correct.
* **Private** and may change: anything else, including the Triton
  kernels (``_fwd_*``, ``_bwd_*``, ``_fwd_inf_*`` and all of
  ``_conv_norm_kernels.py`` and ``_block_kernels.py``), the CPU fallback
  (``_cheri_conv_norm_cpu``), the CheriBlock weight-cast buffers
  (``_w1_eval_bf16``, ``_w2_eval_bf16``, ``_w2_eval_native``), and the
  model's checkpoint-payload helper
  (``_init_kwargs``).


Development install
-------------------

For development, install in editable mode with the ``docs`` extra:

.. code-block:: bash

   git clone https://github.com/jmschrei/cherimoya.git
   cd cherimoya
   pip install -e .[docs]

The ``docs`` extra adds ``sphinx``, ``furo``, and
``sphinx-copybutton``, which you need to build this documentation
locally:

.. code-block:: bash

   cd docs
   sphinx-build -b html . _build

The build produces ``docs/_build/index.html``. Read the Docs builds
with ``docs/requirements.txt`` alone, without installing the package;
``conf.py`` mocks the heavy dependencies so autodoc can import it
anyway.


Running the tests
-----------------

The test suite lives in ``tests/`` and uses pytest.

.. code-block:: bash

   pytest tests/

Test files. ``tests/`` covers the library, ``tests/commands/`` covers
the ``cherimoya`` CLI:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - Covers
   * - ``tests/test_cheri.py``
     - Cheri Block forward parity (CPU vs training Triton vs
       inference megakernel), backward parity against CPU
       autograd, weight-cache invalidation, models made in
       inference mode, dtype matrix.
   * - ``tests/test_cpu_inference.py``
     - Predictions on the CPU without gradients match those of the
       model's modules, which still run for a model with hooks or
       replaced layers, under autocast and in ``torch.func`` transforms.
   * - ``tests/test_cheri_autotune.py``
     - The first backward at a shape no earlier test has used, which
       is the only way the autotune path can be exercised.
   * - ``tests/test_conv_norm_kernels.py``
     - The fixed-warp training kernels return the bits of the
       autotuned ones, and a model using them traces as one graph.
   * - ``tests/test_block_kernels.py``
     - The training function's error against float64 stays within a
       bound set by the module path's, and it runs only when no hook
       or replaced module would be skipped.
   * - ``tests/test_inference_kernels.py``
     - Predictions without gradients match the module path's, the stem
       has float32's precision, hooks are called, a batch of one matches
       a larger one, long outputs are averaged without a large buffer,
       changing batch sizes reuse one compiled graph, and one compiled
       model takes several lengths.
   * - ``tests/test_large_batches.py``
     - Batches with more than 2\ :sup:`31` values per tensor on a GPU:
       predictions and gradients match a small batch's, eager and
       compiled, and memory before the tensors is not written to. They
       need up to 50 GB of free GPU memory and are skipped without it.
   * - ``tests/test_muon.py``
     - The batched Muon step's error against float64, its state dict,
       and the grouped update of the weight average.
   * - ``tests/test_model.py``
     - Full Cherimoya forward/backward parity, no_grad ==
       grad-enabled equivalence, and save/load round trips.
   * - ``tests/test_compile.py``
     - ``compile`` / ``compile_mode`` semantics, and that neither
       leaks into a saved checkpoint's config.
   * - ``tests/test_training.py``
     - Lightning training against a reference loop, bitwise on CPU;
       the best and final EMA checkpoints; the columns and layout of
       ``{name}.log`` and ``{name}.detailed.log``; the measures that use
       validation negatives, and that negatives leave the peak-only
       columns unchanged; early stopping; the
       guards against a training set smaller than one batch and an
       unknown ``dtype``; validation shards covering every row once.
   * - ``tests/test_io.py``
     - ``PeakGenerator`` and ``PeakNegativeSampler`` reproducibility,
       per-epoch determinism, multi-worker equivalence, and
       ``ShardedEpochSampler`` matching one rank's sequence across
       ranks.
   * - ``tests/test_ema.py``
     - EMA update/apply/restore semantics, including the interaction
       with the Cheri Block eval-time weight cache.
   * - ``tests/test_losses.py``
     - ``_mixture_loss`` shapes and edge cases.
   * - ``tests/test_performance.py``
     - Evaluation-metric correctness, including the grouped and
       ``within_peak_`` variants.
   * - ``tests/test_wrappers.py``
     - The output wrappers on their own and composed over
       ``ControlWrapper``.
   * - ``tests/test_deep_lift_shap_engine.py``
     - The fast DeepLIFT/SHAP engine against tangermeme's
       ``deep_lift_shap`` on small models, with four kinds of
       references, for the log-counts, the profile and the negative
       entropy: hypothetical attributions, outputs, convergence deltas,
       step-size invariance, and its two convergence warnings. With one
       reference per sequence, the profile heads' attributions against the
       fast PISA engine's, weighted by the head's multipliers.
   * - ``tests/test_deep_lift_shap_paths.py``
     - :func:`~cherimoya.deep_lift_shap.deep_lift_shap`'s choice between
       tangermeme's ``deep_lift_shap`` and the fast path: ``fast=False``
       against tangermeme bit for bit, the fast path against it within
       rounding, what takes tangermeme's path, the check of the whole
       input, and the fallback when the fast path disagrees or raises.
   * - ``tests/test_deep_lift_shap_engine_cuda.py``
     - The engine on a GPU: its CUDA passes against the CPU path and its
       compiled passes against eager ones, both against float64, for
       every output; a run
       at the default model's size, for what compiles, the host
       synchronizations and the memory; more sequence lengths than
       Dynamo's recompile limit; recovery from running out of memory.
   * - ``tests/test_pisa_engine.py``
     - The fast PISA engine against tangermeme's ``pisa`` on small
       models, with five kinds of references, one of them drawn by each
       side: hypothetical attributions at every output position, the
       references, outputs, convergence deltas, chunk-size invariance,
       and its convergence warning.
   * - ``tests/test_pisa_paths.py``
     - :func:`~cherimoya.pisa.pisa`'s choice between tangermeme's
       ``pisa`` and the fast path: ``fast=False`` against tangermeme bit
       for bit, the fast path against it within rounding, a stranded
       channel with a control track, what takes tangermeme's path, the
       check of the whole input and of ``channel``, and the fallback when
       the fast path disagrees or raises.
   * - ``tests/test_pisa_engine_cuda.py``
     - The PISA engine on a GPU: its CUDA passes against the CPU path and
       its compiled passes against eager ones, both against float64, with
       the blocks in PyTorch and in the Triton kernels; each kernel path
       at the filter counts the tiny models miss; the fallback to PyTorch
       where a kernel does not fit the GPU; when the kernels run in TF32;
       a run at the default model's size, for what compiles, the host
       synchronizations and the memory; more sequence lengths than
       Dynamo's recompile limit; recovery from running out of memory.
   * - ``tests/test_saturation_mutagenesis_engine.py``
     - The fast saturation mutagenesis engine against small models in
       float64: exact with the whole sequence as the window, and close
       with the window an edit reaches; the heads at any trimming; which
       edits run again in full; and the models it does not take.
   * - ``tests/test_saturation_mutagenesis.py``
     - :func:`~cherimoya.saturation_mutagenesis.saturation_mutagenesis`:
       ``fast=False`` against tangermeme bit for bit, the fast path
       against it for every output, signal group and span, what takes
       tangermeme's path, and the fallback when the predictions are
       wrong or not finite, also for a model that barely responds to
       edits; the choice of the faster path; autocasting.
   * - ``tests/test_saturation_mutagenesis_cuda.py``
     - The engine's Triton kernels against float64, over filter counts,
       numbers of blocks and tile sizes; activations and fields of more
       than 2\ :sup:`31` values; the fallback to a smaller tile;
       that neither ``dtype`` nor autocasting changes the fast path; and,
       with two GPUs, a GPU that is not the current one.
   * - ``tests/test_variant_effect.py``
     - :func:`~cherimoya.variant_effect.variant_effect`'s exact path
       against predictions for sequences spliced by hand, for
       substitutions, insertions, deletions, signal groups and a control
       track; the kinds of input; which variants are kept; and the models
       that the fast path does not take.
   * - ``tests/test_variant_effect_cuda.py``
     - The variant effect engine's Triton kernels against the same method
       in float64, over filter counts and numbers of blocks; the exact
       path's kernels against the model in float64, in a batch of more
       than 2\ :sup:`31` values, and the models and weights they are not
       used for; the placing of references; the fast path against the
       exact one; the fallback when its effects are wrong or not finite
       or it raises; and, with two GPUs, a GPU that is not the current
       one.
   * - ``tests/test_analysis_functions.py``
     - What the attribution functions, ``saturation_mutagenesis`` and
       ``variant_effect`` share: importing without Triton, wrapped models,
       ``torch.inference_mode``, hooks, autocasting, threads, numpy
       integers and, with two GPUs, a GPU that is not the current one.
   * - ``tests/test_utils.py``
     - JSON merge and default-handling helpers.
   * - ``tests/commands/test_fit.py``
     - The fit step's wiring: the settings, accelerator and schedule
       lengths it passes to :func:`cherimoya.training.fit`, seed
       handling across ranks, parameter routing to the three
       optimizers, and the fit defaults.
   * - ``tests/commands/test_pipeline.py``
     - Which keys a hand-written pipeline JSON may leave out.
   * - ``tests/commands/test_pipeline_dry_run.py``
     - ``dry_run`` emitting the per-step JSONs and nothing else.
   * - ``tests/commands/test_step_skipping.py``
     - ``skip`` and the marginalization guard returning rather than
       ending the interpreter.
   * - ``tests/commands/test_config_keys.py``
     - Every key the pipeline declares for a step is one that step's
       subcommand reads.
   * - ``tests/commands/test_compile_knob.py``
     - The ``compile`` keys reaching ``Cherimoya.load`` from each
       subcommand that loads a model.
   * - ``tests/commands/test_attribute_to_seqlets.py``
     - The seam between the two: the coordinate ``seqlets`` reports
       is the genome position of the base ``attribute`` scored.
   * - ``tests/commands/test_attribute_fast.py``
     - ``cherimoya attribute``'s ``fast`` key: its default, the files the
       fast path writes against ``"fast": false``'s, and the values
       refused before the model is loaded.
   * - ``tests/commands/test_attribute.py``,
       ``test_seqlets.py``, ``test_evaluate.py``,
       ``test_marginalize.py``, ``test_negatives.py``,
       ``test_install_skill.py``
     - The remaining subcommands, one file each.

Fixtures shared across the CLI tests — a pipeline JSON naming real
input files, and a runner for it — live in
``tests/commands/conftest.py``.

Markers:

* ``@pytest.mark.cuda`` — requires a CUDA device; skipped on
  CPU-only hosts.
* ``@pytest.mark.triton`` — requires both a CUDA device and a
  Triton install.

Both markers are wired through ``tests/conftest.py``, which also
disables ``torch.compile`` for the suite so tests don't pay the
several-minute autotune cost on every run.

To run only the CPU-safe subset:

.. code-block:: bash

   pytest tests/ -m "not cuda and not triton"

To run only the GPU parity tests:

.. code-block:: bash

   pytest tests/ -m "cuda or triton"


What continuous integration does and does not cover
---------------------------------------------------

Three jobs run on every pull request and every push to ``main``:

* ``pytest`` — the CPU suite on Python 3.10 through 3.13.
* ``docs`` — the Sphinx build with ``-W``, so a broken ``:doc:`` or
  ``:ref:`` link fails the build. ``conf.py`` mocks every heavy
  import, so this job does not check that the package imports; the
  ``pytest`` job does.
* ``lint`` — ``ruff`` restricted to syntax errors, undefined names and
  broken comparisons. The full default rule set reports findings on
  this tree that are worth fixing but are a separate change from
  adding the gate.

**No hosted runner has a GPU, so nothing in CI exercises the CUDA or
Triton paths.** That includes the three-way forward parity between the
CPU fallback, the training Triton kernel and the inference megakernel,
which is the invariant most worth protecting. Before merging anything
that touches a kernel, a ``state_dict``, module structure or the
count/profile heads, run both of these on a machine with a GPU:

.. code-block:: bash

   pytest tests/ -m "cuda or triton"
   python compat/run.py --a origin/main --b HEAD --preset full

``compat/`` is gitignored local tooling; see its README first.


Benchmarking
------------

The forward-path timings in :doc:`benchmarks` come from
``bench_kernels.py``, a local development script that is not tracked
in git or shipped with the package. That page gives the measurement
methodology and the agreement between the four paths.


Coding conventions
------------------

* **Tabs, not spaces.** The codebase uses tab indentation throughout.
* **Channels-last layout** ``(N, L, C)`` is used inside the Cheri
  Block backbone. The input stem and output heads do the necessary
  transpositions. New blocks should follow the same convention.
* **fp32 for normalization statistics** even under bf16 autocast.
  Both the CPU fallback and the Triton kernels accumulate ``sum`` /
  ``sq_sum`` in fp32; this is load-bearing for stability and
  shouldn't be changed casually.
* **Triton autotune keys.** The autotuned training kernels are keyed by
  ``(C, L)`` so the same configuration is reused across batches with
  the same shapes; the inference kernels are keyed by ``C`` and ``L``
  with ``WRITE_Y`` (stats), or by ``C``, ``H`` and ``RECOMPUTE_CONV``
  (norm and MLP).
  Adding a new kernel that depends on a new shape parameter should
  add that parameter to the key.
* **No public bias terms inside Cheri Blocks.** The input stem,
  profile head, and count head use biases; the block layers do not.
  This is intentional (see :doc:`architecture`).
