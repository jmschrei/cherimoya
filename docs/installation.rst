Installation
============

Cherimoya needs Python 3.10 or later and PyTorch 2.9 or later.

.. code-block:: bash

   pip install cherimoya          # or: uv pip install cherimoya

From source:

.. code-block:: bash

   git clone https://github.com/jmschrei/cherimoya.git
   cd cherimoya
   pip install -e .               # or: uv pip install -e .

A Docker image is published on every push to ``main``:

.. code-block:: bash

   docker pull ghcr.io/jmschrei/cherimoya:latest

Training needs an NVIDIA GPU at any realistic scale. Without one, the package
installs and a trained model runs, with PyTorch operations in place of the GPU
kernels.

.. note::

   The GPU kernels are written in `Triton
   <https://github.com/triton-lang/triton>`_, which is installed from PyPI on
   Linux. Triton publishes no wheels for macOS or Windows, so the model runs
   on PyTorch operations there. With an unusual CUDA version, Triton may need
   to be built against it; see the Triton README.

.. admonition:: A note on compatibility with GPU architecture ``sm_70``

   To run on an ``sm_70`` GPU such as the V100, install ``torch`` from the
   CUDA 12.6 index before installing Cherimoya:

   .. code-block:: bash

      uv pip install torch --index-url https://download.pytorch.org/whl/cu126
      uv pip install cherimoya

   Check that ``sm_70`` is listed:

   .. code-block:: bash

      python -c "import torch; print(torch.cuda.get_arch_list())"


.. _smoke-test:

Verifying the installation
--------------------------

.. code-block:: python

   import torch
   import cherimoya
   from cherimoya import Cherimoya

   print(cherimoya.__version__)

   device = "cuda" if torch.cuda.is_available() else "cpu"
   model = Cherimoya(n_filters=128, n_layers=9).to(device)
   X = torch.randn(2, 4, 2114, device=device)

   with torch.no_grad():
       y_profile, y_counts = model(X)

   print(y_profile.shape)   # torch.Size([2, 1, 1000])
   print(y_counts.shape)    # torch.Size([2, 1])

The first call on a GPU spends a few seconds tuning the kernels; see
:doc:`troubleshooting` if it stays slow. This checks prediction only. To check
the command-line tools as well, run the pipeline on a small experiment, such as
a CTCF ChIP-seq from ENCODE with its control, by following
:doc:`recipes/chipseq_tf`.

Importing ``cherimoya`` changes two PyTorch settings for the whole process: it
sets ``torch.backends.cudnn.benchmark`` to ``True`` and
``torch.set_float32_matmul_precision`` to ``'high'``, which lets float32 matrix
products on a GPU use TF32. Set them back after the import if other code in the
process needs PyTorch's defaults.


Hardware expectations
---------------------

* The default training configuration (``batch_size=64``, ``in_window=2114``,
  ``n_filters=128``, 9 layers) fits on a GPU with 16 GB of memory, and so does
  inference with a batch size of 512.
* The memory of the GPU goes mostly to the activations, which scale with
  ``batch_size``, ``in_window`` and ``n_filters``. If it runs out, lower
  ``batch_size`` first.
* The memory of the host goes mostly to the signals when there are many
  tracks. ``signal_dtype`` lowers it; see :doc:`cli`.
* With :ref:`several GPUs <cli-several-devices>`, each holds an equal part of
  the batch, and each has a process that loads the whole training set into
  host memory.

:doc:`benchmarks` has measured speeds.


Dependencies
------------

These are installed automatically. The lower bounds are minimums, not tested
versions: the test suite runs against the latest release of each package.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Package
     - Used for
   * - ``torch`` (≥ 2.9)
     - The model and its training.
   * - ``triton`` (≥ 3.5.1, Linux only)
     - The GPU kernels.
   * - ``lightning`` (≥ 2.6.1)
     - The training loop: multi-GPU training, checkpoints and early stopping.
   * - ``tangermeme`` (≥ 1.8.0)
     - Loading sequences and signals, attribution, seqlets, and matching
       negatives.
   * - ``bpnet-lite`` (≥ 1.0.0)
     - The profile loss, the training log and the marginalization report.
   * - ``figwig[bam2bw]`` (≥ 0.4.0)
     - Reading figwig files, and converting reads to bigWigs.
   * - ``macs3``
     - Calling peaks in the pipeline.
   * - ``modisco`` (≥ 2.0)
     - Finding motifs in the pipeline.
   * - ``pyfaidx`` (≥ 0.8), ``pysam``
     - Reading FASTA files, and BAM files in ``cherimoya detect-shift``.
   * - ``scikit-learn`` (≥ 1.7.2)
     - The AUROC and AUPRC of peaks against negatives.
   * - ``numpy`` (≥ 1.14.2), ``scipy`` (≥ 1.0), ``pandas`` (≥ 1.3.3)
     - Numerical and tabular data.
   * - ``h5py`` (≥ 3.7), ``seaborn`` (≥ 0.11.2)
     - The files of TF-MoDISco, and plots.
   * - ``tqdm`` (≥ 4.64.1)
     - Progress bars.

``pip install -e .[docs]`` adds what building this documentation needs.
