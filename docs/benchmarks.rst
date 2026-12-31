Benchmarks
==========

Measured times of the forward passes. :doc:`architecture` describes the paths
and gives how closely they agree.


Forward timing
--------------

Time per call (ms) of a single :class:`~cherimoya.CheriBlock` with 128 channels
and a dilation of 4 on 1,024 positions. These were measured on an NVIDIA H200
with PyTorch 2.12 and Triton 3.7, after a warmup, as the median of 50-100
iterations and the mean of two runs. ``training-fwd`` is the forward pass of the
training function. The other two columns are the inference megakernel, with and
without a call of ``.eval()`` first.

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
     - 0.108
     - **0.047**
     - 0.062 (+33%)
   * -
     - bf16
     - 0.129
     - **0.046**
     - 0.050 (+9%)
   * -
     - fp16
     - 0.132
     - **0.047**
     - 0.051 (+9%)
   * - N=64
     - fp32
     - 0.131
     - **0.073**
     - 0.081 (+10%)
   * -
     - bf16
     - 0.137
     - **0.051**
     - 0.054 (+6%)
   * -
     - fp16
     - 0.136
     - **0.051**
     - 0.053 (+5%)
   * - N=512
     - fp32
     - 0.740
     - **0.449**
     - 0.457 (+2%)
   * -
     - bf16
     - 0.712
     - **0.343**
     - 0.346 (+1%)
   * -
     - fp16
     - 0.713
     - **0.339**
     - 0.345 (+2%)

``.eval()`` lets each block convert its weights to bfloat16 once and keep the
result; see :doc:`api/cheri`. Without it, every call converts them again, which
costs 3 to 16 μs per block: 5-33% at a batch size of up to 64 and 1-2% at 512.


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
     - 0.20
     - 33
   * -
     - bf16
     - 0.23
     - 33
   * -
     - fp16
     - 0.27
     - 33
   * - 8
     - fp32
     - 0.29
     - 41
   * -
     - bf16
     - 0.27
     - 37
   * -
     - fp16
     - 0.30
     - 37
   * - 64
     - fp32
     - 1.37
     - 166
   * -
     - bf16
     - 1.16
     - 69
   * -
     - fp16
     - 1.15
     - 69
   * - 512
     - fp32
     - 9.40
     - 1,321
   * -
     - bf16
     - 7.65
     - 529
   * -
     - fp16
     - 7.52
     - 529


Prediction on the CPU
---------------------

Without gradients, the default model took 5.0 ms per sequence at a batch size of
64 with 16 threads. Calling its blocks one at a time took 20.9 ms, and 10.0 ms
with those compiled. The error against float64 is about the same.


Caveats
-------

* These are forward passes. A training step also has a backward pass and the
  optimizers, which the megakernel does not touch.
* Times on other GPUs differ.
* The first call to a Triton kernel is much slower, because Triton times several
  configurations and keeps the fastest. The results of that call are as accurate
  as those of later ones.
