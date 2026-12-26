Benchmarks
==========

This page reports measured timing and numerical agreement for the
forward paths of the Cheri Block across batch sizes, input dtypes, and
eval mode. See :doc:`architecture` for the description of each path.

Setup
-----

All numbers below were measured on a single NVIDIA H200 with PyTorch
2.12 and Triton 3.7. Each measurement uses a warmup phase to lock in
Triton autotune configurations before the timed iterations begin;
reported numbers are the median over 50-100 iterations.

These numbers were produced by ``bench_kernels.py``, a local
development script that lives in the repository root but is not tracked
in git or shipped with the package.

Forward timing
--------------

Per-call latency (ms) for a single :class:`~cherimoya.CheriBlock` at
``L=1024, C=128, dilation=4``, the mean of two runs. ``training-fwd`` is
the forward of the training function. The two right-most columns dispatch the inference megakernel;
the right-most one shows what happens when the model is left in
training mode but called under ``torch.no_grad()``.

.. list-table::
   :header-rows: 1
   :widths: 10 10 22 28 30

   * - Batch
     - dtype
     - training-fwd
     - megakernel + ``.eval()``
     - megakernel, no ``.eval()``
   * - N=16
     - fp32
     - 0.110
     - **0.047**
     - 0.063 (+34%)
   * -
     - bf16
     - 0.130
     - **0.045**
     - 0.052 (+16%)
   * -
     - fp16
     - 0.126
     - **0.043**
     - 0.048 (+12%)
   * - N=64
     - fp32
     - 0.132
     - **0.075**
     - 0.084 (+12%)
   * -
     - bf16
     - 0.169
     - **0.055**
     - 0.058 (+5%)
   * -
     - fp16
     - 0.168
     - **0.055**
     - 0.057 (+4%)
   * - N=512
     - fp32
     - 0.742
     - **0.474**
     - 0.483 (+2%)
   * -
     - bf16
     - 0.712
     - **0.369**
     - 0.372 (+1%)
   * -
     - fp16
     - 0.713
     - **0.367**
     - 0.371 (+1%)

The megakernel is dispatched automatically whenever
``torch.is_grad_enabled()`` is ``False`` and the MLP hidden width
(``expansion * n_filters``) is a multiple of 16, with at least 16
filters. To hit the *fast*
megakernel path, also call ``.eval()`` on the model: this
materializes the bf16 weight cast as a non-persistent buffer once,
outside the compiled forward, so the cast is reused across calls
instead of being recomputed every call. At small batch (N≤64) the
no-eval inline-cast path adds 4-34%; at production batch (N=512)
the overhead is ~1-2% because the per-call cast cost is a fixed
3 to 16 μs while the megakernel runtime scales with the batch. Training
is unaffected by the eval cache — it only fires under no_grad.

On the default 9-layer, 128-filter model over a batch of 4 sequences
of 2114 bp, the CPU, training-kernel and prediction paths differ by at
most **1.1e-04 max-abs** on the profile logits at fp32, whose largest
magnitude is 0.36 -- 3.0e-04 under fp16 autocast and 2.2e-03 under bf16
autocast. A trained
checkpoint runs through any path and gives predictions that agree to
those bounds; they are not bitwise identical. :doc:`architecture` has
the full table. Running the megakernel with bf16 or fp16 inputs
(after ``model.to(dtype)``) drifts to ~3e-2 / ~4e-3 max-abs
respectively, dominated by the reduced-precision MLP dot. The
detailed breakdown of which path pairs agree to fp32 precision vs.
the bf16 weight cast is in :doc:`architecture`.


Whole-model prediction
----------------------

Time per call, and peak memory allocated on top of the model and its
input, of the default 9-layer, 128-filter model on sequences of 2,114 bp
on an H200, after ``.eval()``, under ``torch.no_grad()``, with
``compile_mode="default"`` and PyTorch 2.16. Reduced precision is by
``torch.autocast``.

.. list-table::
   :header-rows: 1

   * - Batch
     - dtype
     - ms
     - MiB
   * - 1
     - fp32
     - 0.22
     - 33
   * -
     - bf16
     - 0.30
     - 33
   * -
     - fp16
     - 0.27
     - 33
   * - 8
     - fp32
     - 0.30
     - 40
   * -
     - bf16
     - 0.34
     - 37
   * -
     - fp16
     - 0.32
     - 37
   * - 64
     - fp32
     - 1.43
     - 166
   * -
     - bf16
     - 1.26
     - 69
   * -
     - fp16
     - 1.20
     - 69
   * - 512
     - fp32
     - 9.72
     - 1,321
   * -
     - bf16
     - 7.99
     - 529
   * -
     - fp16
     - 7.88
     - 529


Caveats
-------

* The numbers above are for *forward* passes only. Training step time
  is dominated by the backward pass and the optimizer step, neither of
  which the megakernel touches.
* H200-specific. On older GPUs (A100, V100) the absolute numbers
  change, but the relative ordering CPU ≫ train-fwd > inference-fwd
  holds.
* CPU inference is comfortable for development and one-off evaluation
  on a laptop; only training and high-throughput inference benefit
  from a GPU.
* The autotune step on the first call to any Triton kernel takes
  significant wall time. The warmup pass in ``bench_kernels.py``
  exists specifically to amortize this. If you call the model once
  and observe a slow first call, that is autotune — subsequent calls
  use the cached configuration. The first call is slower but not less
  accurate: the backward kernel declares ``restore_value`` for the
  buffer it overwrites, so autotune's benchmark trials cannot corrupt
  the gradient it returns.
