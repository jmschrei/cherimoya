Installation
============

Requirements
------------

Cherimoya requires:

- Python ≥ 3.10
- PyTorch ≥ 2.9
- A CUDA-capable GPU is **strongly recommended** for training and
  high-throughput inference. A pure-PyTorch CPU fallback path is
  provided for everything except the inference megakernel, so the
  package can be installed and the model can be run on machines
  without a GPU. Training on CPU is impractical at any realistic
  scale.

.. note::

   Cherimoya's custom GPU kernels are written in `Triton
   <https://github.com/triton-lang/triton>`_. On Linux ``triton`` is a
   dependency and is installed automatically from PyPI; with a modern
   CUDA toolkit and a recent PyTorch wheel, this works without any extra
   steps. Triton publishes no wheels for macOS or Windows, so it is not
   installed there, and the model runs on the pure-PyTorch path. On
   unusual configurations (custom CUDA versions) Triton may need to be
   installed against your specific toolchain — see the Triton README for
   details.


Install from PyPI
-----------------

.. code-block:: bash

   pip install cherimoya

Install from source
-------------------

.. code-block:: bash

   git clone https://github.com/jmschrei/cherimoya.git
   cd cherimoya
   pip install -e .

Install with uv
---------------

`uv <https://docs.astral.sh/uv/>`_ is a fast Python package manager that
can be used as a drop-in replacement for pip:

.. code-block:: bash

   uv pip install cherimoya

   # or, from source:
   git clone https://github.com/jmschrei/cherimoya.git
   cd cherimoya
   uv pip install -e .


Dependencies
------------

The following packages are installed automatically. The lower bounds
are taken from ``pyproject.toml``. They are minimums, not tested
versions: the test suite runs against the latest release of each
package, so an older release within a bound is not something Cherimoya
checks.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Package
     - Purpose
   * - ``torch`` (≥ 2.9)
     - Tensor framework and autograd.
   * - ``triton`` (≥ 3.5.1, Linux only)
     - Custom GPU kernels for Cheri Blocks (fwd+bwd) and the inference
       megakernel.
   * - ``lightning`` (≥ 2.6.1)
     - The training loop in :mod:`cherimoya.training`: the ``Trainer``,
       multi-GPU DDP, checkpointing and early stopping.
   * - ``scikit-learn`` (≥ 1.7.2)
     - The AUROC and AUPRC of peaks against negatives, in training
       validation, ``cherimoya evaluate`` and
       :func:`cherimoya.performance.calculate_performance_measures`.
   * - ``numpy`` (≥ 1.14), ``scipy`` (≥ 1.0), ``pandas`` (≥ 1.3.3)
     - Numerical computing and tabular data handling.
   * - ``pyfaidx`` (≥ 0.8)
     - Reading FASTA files in
       :func:`cherimoya.variant_effect.variant_effect`.
   * - ``h5py`` (≥ 3.7)
     - HDF5 I/O for the TF-MoDISco results; Cherimoya itself does not
       import it.
   * - ``tqdm`` (≥ 4.64.1)
     - Progress bars for data loading and training.
   * - ``tangermeme`` (≥ 1.8.0)
     - Sequence loading, attribution (DeepLIFT/SHAP and saturation
       mutagenesis), and
       seqlet extraction primitives. The floor is tight because
       Cherimoya uses a wide slice of this package: the tensor functions
       of the DeepLIFT rules, which
       :func:`~cherimoya.deep_lift_shap.attribution_ops` and the fast
       engine call, and ``dinucleotide_shuffle``'s per-sequence seeds
       (both new in 1.6.0), and the log-softmax rule that
       ``output="negative_entropy"`` needs (new in 1.7.0),
       ``extract_loci``'s ``signal_dtype`` and ``in_signal_dtype`` (new
       in 1.8.0) and ``return_mask``, ``io._interleave_loci``,
       ``predict``'s dtype/device handling,
       ``seqlet.recursive_seqlets``, ``utils.example_to_fasta_coords``
       and ``match.extract_matching_loci``.
   * - ``bpnet-lite`` (≥ 1.0.0)
     - The multinomial NLL profile loss (``MNLLLoss``) and training
       ``Logger`` used during fitting, and ``marginalization_report``
       used by the marginalize subcommand.
   * - ``macs3``
     - Peak calling, invoked by the ``pipeline`` subcommand.
   * - ``figwig[bam2bw]`` (≥ 0.4.0)
     - Reading signals from figwig files, and
       BAM/SAM/fragment file → bigWig conversion with the
       ``figwig bam2bw`` command; used by the ``pipeline`` subcommand
       and supports remote input URLs.
   * - ``modisco`` (≥ 2.0)
     - TF-MoDISco motif discovery, invoked by the ``pipeline``
       subcommand.
   * - ``seaborn`` (≥ 0.11.2)
     - Plotting used by the marginalization report.


Optional dependencies
---------------------

Documentation build dependencies (``sphinx``, ``furo``,
``sphinx-copybutton``) are listed under the ``docs`` extra in
``pyproject.toml`` and can be installed with ``pip install -e .[docs]``.


Verifying the installation
--------------------------

.. code-block:: python

   import cherimoya
   print(cherimoya.__version__)

   from cherimoya import Cherimoya
   model = Cherimoya(n_filters=128, n_layers=9)
   print("Parameters:", sum(p.numel() for p in model.parameters()))

The default 9-layer model has roughly 610K parameters. The package will
import and the model will instantiate without a GPU; a CUDA device is
only needed when you call ``.cuda()`` or pass tensors that live on a
GPU.


Hardware expectations
---------------------

The default 9-layer, 128-filter Cherimoya model is small (~610K
parameters). The dominant memory cost during training is the
activations, which scale linearly with ``batch_size``, ``in_window``
and ``n_filters``; the optimizer state is a small multiple of the
parameter count.

In practice:

* The default training configuration (``batch_size=64``,
  ``in_window=2114``, ``n_filters=128``, 9 layers) fits comfortably on
  a 16 GB GPU.
* Inference at ``batch_size=512`` (the CLI default) fits on the same
  hardware.
* If you have less VRAM, reduce ``batch_size`` first; reducing
  ``n_filters`` is a secondary lever.
* With several GPUs, ``devices`` splits each batch across them, so
  each GPU holds ``batch_size / devices`` examples. Each GPU's process
  also loads the whole training set into host memory, so host memory
  scales with ``devices``. See :ref:`training on several devices
  <cli-several-devices>`.
* Host memory during training is mostly the signals when there are many
  tracks. For bigWigs of read counts, ``signal_dtype`` set to
  ``"uint16"`` halves them, and signals from figwig files are held in a
  narrow dtype without setting it; see :doc:`cli`.

Training time scales linearly with peak count and epochs and is
dominated by the dataloader for typical configurations. For a
ChIP-seq target with a few tens of thousands of peaks and the default
schedule, full training is a tens-of-minutes operation on a
modern data-center GPU. See :doc:`benchmarks` for measured forward
times.

.. admonition:: A note on compatibility with GPU architecture ``sm_70``

   To run on an ``sm_70`` GPU such as the V100, install ``torch`` from the
   CUDA 12.6 index before installing Cherimoya:

   .. code-block:: bash

      uv pip install torch --index-url https://download.pytorch.org/whl/cu126
      uv pip install cherimoya

   Check that ``sm_70`` is listed:

   .. code-block:: bash

      python -c "import torch; print(torch.cuda.get_arch_list())"


Smoke test
----------

The fastest way to confirm a working install end-to-end is to
instantiate a model, run one forward pass on random input, and check
that the output shapes are right:

.. code-block:: python

   import torch
   from cherimoya import Cherimoya

   model = Cherimoya(n_filters=128, n_layers=9)
   if torch.cuda.is_available():
       model = model.cuda()

   X = torch.randn(2, 4, 2114)
   if torch.cuda.is_available():
       X = X.cuda()

   with torch.no_grad():
       y_profile, y_counts = model(X)

   print(y_profile.shape)   # torch.Size([2, 1, 1000])
   print(y_counts.shape)    # torch.Size([2, 1])

If both shape prints match, your install is working through every
forward path the model uses. The first call on GPU will spend a
few seconds in Triton autotune — see
:doc:`troubleshooting` if it stays slow.

To run the full CLI pipeline end-to-end on real data, pick a small
ChIP-seq target from ENCODE (CTCF in K562, for example), download
the BAM and matched input BAM, and follow :doc:`recipes/chipseq_tf`.
A short ChIP-seq dataset with ~30k peaks completes the full
peak-calling-through-MoDISco pipeline in tens of minutes on a single
modern GPU.
