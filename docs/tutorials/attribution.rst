Attribution and Motif Analysis
==============================

This tutorial covers per-base attribution, seqlet extraction, and
TF-MoDISco motif discovery using a trained Cherimoya model.

For ref/alt and per-variant scoring see :doc:`variant_effect`.


What are attributions?
----------------------

Attributions quantify how much each base in the input sequence
contributes to the model's prediction. ``cherimoya attribute``
computes hypothetical importance scores with **DeepLIFT/SHAP** by
default — gradients propagated relative to dinucleotide-shuffled
reference sequences — and with **saturation mutagenesis** —
evaluating every single-nucleotide substitution and taking the
predicted delta — when ``algorithm`` is ``"saturation_mutagenesis"``.
Either way the output array has shape ``(n_examples, 4, window)``: one
score per base per position.

These scores are commonly used to:

* identify transcription factor binding sites,
* discover *de novo* motifs (via TF-MoDISco), and
* understand regulatory grammar.


Computing attributions (CLI)
----------------------------

.. code-block:: bash

   cherimoya attribute -p attribute_params.json

Example JSON:

.. code-block:: json

   {
       "model": "my_model.torch",
       "sequences": "hg38.fa",
       "loci": "peaks.narrowPeak",
       "chroms": ["chr2", "chr4", "chr5"],
       "algorithm": "deep_lift_shap",
       "output": "logcounts",
       "group": 0,
       "batch_size": 64,
       "device": "cuda",
       "ohe_filename": "attributions.ohe.npz",
       "attr_filename": "attributions.attr.npz",
       "idx_filename": "attributions.idx.npy"
   }

``output`` controls what is being attributed to:

* ``"logcounts"`` — attribute to total predicted log-counts (recommended
  for most analyses; uses :class:`cherimoya.LogCountWrapper`).
* ``"profile"`` — attribute to the predicted profile shape (uses
  :class:`cherimoya.ProfileWrapper`).
* ``"negative_entropy"`` — attribute to how peaked the predicted profile
  is, ``sum(p * log(p))`` of its softmax (uses
  :class:`cherimoya.NegativeEntropyWrapper`).

``group`` selects which signal group of a multi-group model is
attributed (see :doc:`../multi_task`); for a single-group model the
default, ``0``, is the whole output.

``algorithm`` chooses the method:

* ``"deep_lift_shap"`` (default) —
  :func:`cherimoya.deep_lift_shap.deep_lift_shap`, with ``n_shuffles``
  dinucleotide-shuffled references per sequence and Cherimoya's DeepLIFT
  rules registered. It runs ``tangermeme.deep_lift_shap``, or a fast
  path (below). ``batch_size`` counts
  sequence-reference pairs, each run forward and backward, on
  tangermeme's path.
* ``"saturation_mutagenesis"`` — ``tangermeme.saturation_mutagenesis``,
  forward passes only, three per attributed position.

The model is loaded uncompiled by default. ``"compile": true`` compiles
it for saturation mutagenesis only; DeepLIFT/SHAP never compiles, since
its backward hooks cause graph breaks and recompiles. Neither algorithm ran
faster compiled in our measurements, and compiling lengthened the first
call.

``fast``, true by default, lets DeepLIFT/SHAP take the fast path, which
runs several times faster on a GPU and is checked against tangermeme's
``deep_lift_shap`` on every job that uses it (see `The DeepLIFT/SHAP fast
path`_). ``"fast": false`` always uses tangermeme's ``deep_lift_shap``.

The CLI automatically:

1. Loads sequences from ``loci`` on ``chroms`` and filters out any
   example containing an ``N`` over the input window.
2. Wraps the model with :class:`cherimoya.ControlWrapper` (passing
   zero controls if the model has none) and then with the chosen
   output wrapper.
3. Runs the chosen algorithm and keeps the central ``attr_window``
   (default 400) bp of each input. DeepLIFT/SHAP attributes the whole
   input window and the centre is sliced out; saturation mutagenesis
   only mutates the centre.
4. Writes one-hot encoded inputs to ``ohe_filename``, hypothetical
   importance scores to ``attr_filename``, and a boolean mask
   (``idx_filename``) recording which loci survived the N-filter, so
   that downstream stages can re-align the attribution rows back to
   the original locus list.

The ``.npz`` outputs store the array under key ``arr_0``
(``numpy.savez_compressed`` default).


Computing attributions (Python)
-------------------------------

This is what ``cherimoya attribute`` does with its defaults:
DeepLIFT/SHAP against 20 dinucleotide-shuffled references per
sequence, keeping the central 400 bp.

.. code-block:: python

   from cherimoya import Cherimoya
   from cherimoya.deep_lift_shap import deep_lift_shap

   # DeepLIFT's backward hooks cannot be traced by torch.compile.
   model = Cherimoya.load("my_model.torch", device="cuda", compile=False)

   X_attr = deep_lift_shap(
       model, X,
       output="logcounts",   # or "profile", or "negative_entropy"
       group=0,
       n_shuffles=20,
       batch_size=64,
       hypothetical=True,
       random_state=0,
   )

   # Keep the central 400 bp of each input sequence.
   mid = X.shape[-1] // 2
   X_attr = X_attr[:, :, mid - 200:mid + 200]

This produces hypothetical importance scores. To get actual
importance, multiply elementwise by the one-hot encoding and sum
across the channel axis:

.. code-block:: python

   importance = (X_attr * X[:, :, mid - 200:mid + 200]).sum(dim=1)

:func:`~cherimoya.deep_lift_shap.deep_lift_shap` wraps the model in
:class:`cherimoya.ControlWrapper`, which supplies zero control tracks, and
in :class:`cherimoya.LogCountWrapper`, :class:`cherimoya.ProfileWrapper`
or :class:`cherimoya.NegativeEntropyWrapper` for ``group``, and registers
Cherimoya's DeepLIFT rules. A tangermeme
function called directly, such as ``tangermeme.deep_lift_shap`` or
``tangermeme.pisa``, needs the same: the wrappers, and
``additional_nonlinear_ops=attribution_ops()``. The rule is required, not
an optimization. ``FusedDilatedConvNorm`` is neither linear nor in
tangermeme's table, so without it the attributions carry no guarantee
that they sum to the change in the prediction. See
:doc:`../api/deep_lift_shap` for what the rule does and why.

tangermeme's ``deep_lift_shap`` attributes output ``target=0`` of the
model it is given. ``LogCountWrapper`` without ``group`` returns one
count per signal group, so on a multi-group model it would silently
attribute group 0 only; pass ``group`` to say which one you mean.
:func:`~cherimoya.deep_lift_shap.deep_lift_shap` raises instead.


The DeepLIFT/SHAP fast path
---------------------------

:func:`~cherimoya.deep_lift_shap.deep_lift_shap` computes attributions on a
fast path where it can, and so does ``cherimoya attribute`` with ``"fast":
true``, its default. The method is tangermeme's: the same rules
(tangermeme's rescale rule at every GELU and the normalization rule of
``conv_norm_op``), the same dinucleotide-shuffled references with the same
seeds, and the same hypothetical projection and mean over references. What
changes is how they are computed:

* Each sequence is forwarded once per step together with its references,
  rather than once per reference: every operation acts on each row alone,
  so the copies of a sequence that ``deep_lift_shap`` forwards are the
  same row.
* The backward runs over the sequence half of each sequence-reference pair
  only. DeepLIFT's rule for a sequence reads the reference's activations
  but never the reference's gradient, so the reference half is never
  needed.
* The forward and backward passes are written out by hand, applying
  tangermeme's rule functions and hypothetical projection, and, on a GPU,
  compiled with ``torch.compile``. Each step's references are drawn with
  one call to tangermeme's ``dinucleotide_shuffle`` while the GPU runs the
  previous step, and the host waits for the GPU once per step.
* The heads. The log-counts' gradient at the model's last residual stream
  is the same for every sequence-reference pair. ``"profile"`` and
  ``"negative_entropy"`` are non-linear in the logits, and their softmax
  couples every position to every other, so their gradient is each
  pair's: the wrappers' rules (tangermeme's product, softmax and
  log-softmax rules) are applied to each pair's logits, in float64, and
  the profile convolution's input gradient carries the result to the
  stream. Below the stream the backward is the same for all three
  outputs.

**When it is used.** The fast path applies to every ``output`` of a
Cherimoya model computed in float32, with dinucleotide-shuffled references
or references passed in. Other dtypes, calls under ``torch.autocast``,
models with hooks, other reference functions and jobs of four sequences or
fewer take tangermeme's ``deep_lift_shap``, and saturation mutagenesis is
unaffected. Where the fast path applies, every
sequence is checked first as tangermeme checks its input, so an unknown
character raises the same error with either path; then the first four
sequences are attributed with tangermeme's ``deep_lift_shap`` and the last
two of them timed. A job that would take tangermeme's path less than thirty
seconds at that rate stays on it, because on a GPU the fast path warms up
the first time a process runs it, compiling its passes, which took 23
seconds on an H200 with empty compile caches and from 7 to 23 seconds with
warm ones in our measurements. Otherwise the fast path
attributes every sequence and is checked against those first four as soon
as it has done them: a
Pearson correlation below 0.9999 or a relative L2 distance above 1e-2 on
any of them, or an error in the fast path, gives a ``RuntimeWarning``, and
tangermeme's ``deep_lift_shap`` attributes the rest.

**How close the two paths are.** On the CPU the tests hold the fast path
to tangermeme's ``deep_lift_shap`` on small models: given the same
references, the attributions of every sequence agree to a relative L2
distance of 1e-9 in float64 and 1e-5 in float32, and each path drawing its
own references, to 1e-5 in float32. On a GPU both paths
compute float32 matrix products in TF32, which ``import cherimoya`` turns
on, and neither is bitwise reproducible, since cuDNN and Triton pick their
kernels by timing in each process. On an H200, over 40 peaks with 20
references each, the per-sequence attributions of the two paths were a
median relative L2 distance of 6.2e-4, 1.2e-4 and 2.5e-4 apart on trained
models with 64, 128 and 256 filters, for the log-counts.

For ``"profile"`` and ``"negative_entropy"`` the tests hold the fast path
on the CPU to tangermeme's ``deep_lift_shap`` in float64, to a relative L2
distance of 1e-9. In float32 they hold both paths to float64: the fast
path within 2e-4 and no more than 1.25 times as far as tangermeme's
float32 path. Its CUDA passes are held to the float64 engine within the
same bounds as the log-counts'. The softmax rules divide small differences
of nearly equal numbers, and float32 loses most of their digits near a flat
profile, as an untrained model predicts, so the fast path computes them in
float64. The two paths can still disagree beyond the check's bounds there,
and ``deep_lift_shap`` then falls back to tangermeme's path with a warning.

**Speed.** On an H200, with 1,000 peaks of 2,114 bp and 20 shuffles each,
the fast path attributed 7,753 sequence-reference pairs per second at
steady state with a 128-filter, 9-layer model, against 986 to 999 for
tangermeme's ``deep_lift_shap`` at a ``batch_size`` of 64 after its first
call. On the CPU with 8 threads, with the same model, it attributed 12.6
pairs per second against 4.6.

On an RTX 3080, with 200 sequences of 2,114 bp and 20 shuffles each and a
64-filter, 8-layer model, the fast path attributed 3,080, 2,946 and 2,929
pairs per second for ``"logcounts"``, ``"profile"`` and
``"negative_entropy"`` at steady state, against 419, 444 and 526 for
tangermeme's ``deep_lift_shap`` at a ``batch_size`` of 64 after its first
call.

**Warnings.** The fast path warns once per call when deltas exceed
``warning_threshold``, and once when the mean delta exceeds 1% of the mean
difference between the outputs of the sequences and their references,
where tangermeme's ``deep_lift_shap`` makes both checks once per batch.


PISA: attributions of every profile position
--------------------------------------------

PISA (pairwise influence by sequence attribution) runs DeepLIFT/SHAP once
for every output position, which gives the attributions of the prediction
at each position to every input nucleotide.
:func:`~cherimoya.pisa.pisa` attributes the profile logits of one
channel, as the model returns them before any softmax, with zero control
tracks and Cherimoya's DeepLIFT rule registered:

.. code-block:: python

   from cherimoya.pisa import pisa

   model = Cherimoya.load("my_model.torch", device="cuda", compile=False)
   X_attr = pisa(model, X, channel=0, random_state=0)

``X_attr`` has shape ``(n_examples, out_length, 4, window)``, where
``out_length`` is ``window - 2 * model.trimming``, the length of the
predicted profile, and ``X_attr[i, j]`` holds the attributions of the
logit at input position ``j + model.trimming``. That is 34 MB per
sequence in float32 for a 2,114 bp window and a 9-layer model. ``channel``
indexes the ``sum(signal_groups)`` profile channels, so the two strands of
a stranded group take two calls.

Like :func:`~cherimoya.deep_lift_shap.deep_lift_shap`, it takes a fast path
where it can, with tangermeme's rules and references and the forward and
rules of the DeepLIFT/SHAP fast path. For every reference of a sequence,
tangermeme's ``pisa`` forwards ``batch_size`` copies of the sequence and of
the reference, and runs a backward over both halves of that batch for
every ``batch_size`` output positions. The fast path:

* forwards each sequence once, together with its references;
* computes the terms of each rule that depend only on the activations, the
  rescale rule's multiplier at each GELU and the normalization rule's
  terms, once per sequence-reference pair, and shares them between all
  output positions;
* runs the backward over the sequence half of each pair only, for a chunk
  of output positions at once, sized from the memory free on the GPU;
* runs each output position's backward only over the input positions it
  reaches. The normalization rule's mean and dot product reach every
  position, but the rule is linear in the gradient, so those parts run
  through the blocks once per sequence, and each output position adds
  them, times its own coefficients;
* computes the gradient at the first convolution's input once, on the
  gradient summed over the references, when every position of every
  reference holds at most one base: the averaged hypothetical attributions
  are linear in each reference's multipliers except at the reference's
  own base, which one kernel computes for each reference.

On a GPU with Triton, the blocks below the top one run in Triton kernels.
With at most 128 filters, one kernel runs each block and keeps its hidden
gradient on chip. With 32 to 256 filters, when a chunk holds enough output
positions, each block forms one matrix per input position, shared by every
output position whose window covers it. Each kernel's tile sizes come from
the GPU's shared memory per block, and a part whose kernel does not fit the
GPU, or that Triton cannot compile, runs in PyTorch instead, with a log
message. The blocks' kernels run only when
``torch.backends.cuda.matmul.allow_tf32`` is on and the GPU's compute
capability is 8.0 or above (importing ``cherimoya`` turns the flag on), and
their matrix products then run in TF32. Otherwise the blocks run in
PyTorch: with TF32 off, PyTorch's float32 matrix products were faster than
the kernels' from 128 filters up.

**When it is used.** The fast path applies to a Cherimoya model with
float32 parameters, with dinucleotide-shuffled references or references
passed in. Calls under ``torch.autocast``, models with hooks, other
reference functions and jobs of two sequences or fewer take tangermeme's
``pisa``. Where the fast path applies, every sequence is
checked first as tangermeme checks its input. Then the first two
sequences are attributed with tangermeme's ``pisa``, and the second of them
is timed. A job that would take tangermeme's path less than thirty seconds
at that rate stays on it. Otherwise the fast path attributes every
sequence and is checked against those first two, as soon as it has done
them, with the bounds of the
DeepLIFT/SHAP fast path, and falls back to tangermeme's ``pisa`` with a
``RuntimeWarning`` when they disagree or the fast path raises. On a GPU,
the fast path's first call in a process compiles its passes and kernels:
in our measurements on an H200, a first call took 5 to 7 seconds longer
than a second one with warm compile caches, and 32 to 40 seconds longer
the first time a model's width was compiled.

**How close the two paths are.** On the CPU the tests hold the fast path
to tangermeme's ``pisa`` on small models, with the same references: the
attributions of every sequence at every output position agree to a
relative L2 distance of 1e-9 in float64 and 1e-5 in float32. On a GPU both
paths compute float32 matrix products in TF32. On an H200, with a trained
128-filter model, the attributions of two peaks by the two paths were a
relative L2 distance of 9.3e-5 and 9.4e-5 apart. Over those 2 peaks with 20
references each, the fast path was as close to float64 as tangermeme's
``pisa`` or closer (median relative L2 distance per sequence):

.. list-table::
   :header-rows: 1

   * - model
     - fast path
     - tangermeme's ``pisa``
   * - 64 filters
     - 1.4e-4
     - 1.7e-4
   * - 128 filters
     - 2.2e-4
     - 2.2e-4
   * - 128 filters, stranded, 2 control tracks
     - 6.0e-4
     - 6.1e-4
   * - 256 filters
     - 1.1e-4
     - 1.4e-4

**Speed.** On an H200, with 2,114 bp peaks, 20 shuffles each and 1,000
output positions, in seconds per peak at steady state:

.. list-table::
   :header-rows: 1

   * - model
     - fast path
     - tangermeme's ``pisa``
   * - 64 filters
     - 0.10
     - 9.40
   * - 128 filters
     - 0.21
     - 17.0
   * - 128 filters, stranded, 2 control tracks
     - 0.21
     - 17.2
   * - 256 filters
     - 0.55
     - 33.0
   * - 512 filters, untrained
     - 2.50
     - 81.4

With TF32 off, ``torch.set_float32_matmul_precision("highest")``, the fast
path took 0.29, 0.81 and 2.39 seconds per peak with 64, 128 and 256
filters.

**Warnings.** The fast path warns once per call when deltas exceed
``warning_threshold``, where tangermeme's ``pisa`` warns once per chunk of
output positions. In TF32, on one peak with 20 references, the deltas of
both paths exceeded the default of 1e-3 for some output positions: the fast
path's for 43 of 20,000 and tangermeme's for 20 with a trained 128-filter
model, and 2,325 and 2,019 with a trained 64-filter model.


Saturation mutagenesis instead of DeepLIFT/SHAP
-----------------------------------------------

Saturation mutagenesis (ISM) makes forward passes only and needs
nothing registered, at the cost of three forward passes per attributed
position: on a 9-layer model over a 2114 bp window, DeepLIFT/SHAP takes
about 5 ms against 73 ms for a central-400 bp ISM, both measured on one
H200 at batch 8. Those are timings of tangermeme's
``saturation_mutagenesis``, which ``cherimoya attribute`` runs with
``"algorithm": "saturation_mutagenesis"``.

In Python, :func:`cherimoya.saturation_mutagenesis.saturation_mutagenesis`
takes the model itself, with ``output`` and ``group`` as in
:func:`~cherimoya.deep_lift_shap.deep_lift_shap`, and has a faster path. Only
the positions between ``start`` and ``end`` are mutated:

.. code-block:: python

   from cherimoya.saturation_mutagenesis import saturation_mutagenesis

   model = Cherimoya.load("my_model.torch", device="cuda")

   mid = X.shape[-1] // 2
   X_attr = saturation_mutagenesis(
       model, X,
       output="logcounts",
       device="cuda",
       hypothetical=True,
       start=mid - 200, end=mid + 200,
   )

**What the fast path does.** It runs the model once on each unedited
sequence, then computes only what each edit changes. A substitution reaches a
window that grows with every block's dilation, and that window is computed in
full. Each block also normalizes over the whole sequence, so an edit changes
every other position too, but only through a mean and a standard deviation.
There, the fast path uses the first-order effect of those two changes, which
it computes once per sequence. The five percent of a sequence's edits that
change the means and standard deviations the most are run again in full.
`ContextOnce <https://arxiv.org/abs/2612.37554>`_ (Yang et al., 2026) also
reuses the activations that edited sequences share, with an exact scheme for
convolutional layers.

**How close it is.** The fast path is an approximation. Running the model on
every edited sequence has an error too, from rounding, because most edits
change a prediction by little compared with the activations that are rounded.
In float32 as well, the blocks compute their matrix products in bfloat16 when
predicting on a GPU.
The fast path computes differences from the unedited sequence and rounds
those. On an H200, with six trained 128-filter ATAC-seq models and one
2,114 bp sequence each, all 6,342 edits were compared with the same model in
float64. The table gives the range over the models and the three outputs of
the relative L2 distance between the edits' effects, and of the largest error
of a single edit as a fraction of the largest effect:

.. list-table::
   :header-rows: 1

   * - path
     - relative L2 distance
     - largest single error
   * - fast path
     - 0.0004 to 0.005
     - 0.0004 to 0.008
   * - default path, float32
     - 0.019 to 0.081
     - 0.006 to 0.020
   * - default path, float16
     - 0.011 to 0.077
     - 0.002 to 0.015
   * - default path, bfloat16
     - 0.064 to 0.505
     - 0.010 to 0.105

The same comparison on six CATv1 models (128 filters, DNase-seq and ATAC-seq)
and six BATv1 models (32 filters, ChIP-seq, stranded, with control tracks set
to zero), with 24 peaks and 24 nonpeaks each, gave these relative L2 distances,
as the median and the largest over the sequences and the three outputs:

.. list-table::
   :header-rows: 1

   * - sequences
     - fast path
     - default, float32
     - default, float16
     - default, bfloat16
   * - CATv1, peaks
     - 0.0005, 0.006
     - 0.027, 0.10
     - 0.022, 0.35
     - 0.16, 2.2
   * - CATv1, nonpeaks
     - 0.0006, 0.007
     - 0.028, 0.08
     - 0.027, 0.31
     - 0.22, 1.7
   * - BATv1, peaks
     - 0.0004, 0.002
     - 0.030, 0.17
     - 0.009, 0.10
     - 0.06, 0.94
   * - BATv1, nonpeaks
     - 0.0006, 0.003
     - 0.029, 0.13
     - 0.009, 0.17
     - 0.06, 1.2

**How fast it is.** On the six ATAC-seq models, all edits of each sequence
after the first took 41 to 51 ms on the fast path, depending on the output,
against 131 to 138 ms on the default path in float32 and 106 to 115 ms in
float16, both at a batch size of 512. The fast path's peak memory was 0.4 GB.
On three of the BATv1 models, it took 22 to 32 ms against 49 to 52 ms in
float32. The first call on a machine compiles the Triton kernels, which took
about 5 seconds.

Each sequence has a cost that does not depend on how many positions are
mutated, about 10 ms in the same setting, so the default path is faster for few
positions: below about 100 at the default batch size of 32. At a batch size of
512, that was below about 200 with 128 filters and 600 with 32. The first
sequence takes longer, because both paths are timed on it: with 128 filters, a
call with one whole sequence took 59 to 103 ms at a batch size of 32 and 103 to
119 ms at 512.

**When it is used.** The fast path applies to a Cherimoya model with float32
parameters, no hooks and no replaced modules, and to sequences without unknown
characters. ``dtype`` applies to the default path only, and the result is in
float32 for a 16-bit ``dtype`` unless ``fast=False``. Both paths are run on
the first sequence, the default path on two batches of its edits, and two things
decide which one is used:

* *Speed.* The faster path is used, without a warning. A job that would take the
  default path less than a tenth of a second stays on it, and the fast path is
  not tried. Two calls near the point where the paths are equally fast can take
  different ones.
* *Agreement.* The two paths' predictions for those batches must agree to within
  3 percent of the largest one in float32, 1 percent in float16 and 5 percent in
  bfloat16, which allows for the default path's rounding. Then 47 edits, 31
  spread over the mutated span and the 16 with the largest effects, are
  predicted with the model in float32 throughout, and the effects of either set
  must agree to within five percent of their size and what rounding explains.
  When they do not, or the fast path raises, a ``RuntimeWarning`` gives the
  reason and the default path is used.

Pass ``fast=False`` to always get tangermeme's result.


Identifying seqlets
-------------------

Seqlets are contiguous subsequences with high attribution scores that
likely correspond to functional elements — binding motifs, in
practice. They are extracted via TF-MoDISco-style recursive seqlet
calling on the (attribution × one-hot) signal.

**CLI:**

.. code-block:: bash

   cherimoya seqlets -p seqlet_params.json

**Python:**

.. code-block:: python

   from tangermeme.seqlet import recursive_seqlets

   importance = (X_attr * X_ohe).sum(dim=1)

   seqlets = recursive_seqlets(
       importance,
       threshold=0.01,
       min_seqlet_len=4,
       max_seqlet_len=25,
       additional_flanks=3,
   )

The default seqlet parameters mirror the CLI defaults (see
:doc:`../cli`). After the recursive call, the CLI converts
example-relative coordinates to genome coordinates using
``tangermeme.utils.example_to_fasta_coords`` and writes a BED file.


tomtom-lite annotation
----------------------

When the pipeline JSON provides a ``motifs`` MEME file, the
``pipeline`` subcommand additionally invokes ``ttl`` (tomtom-lite) on
the seqlet BED to annotate each seqlet with its closest match against
the motif database. This is what produces
``{name}.seqlets_annotated.bed`` and ``{name}.motif_seqlet_count.tsv``.

If you want to run this independently, the equivalent shell call is:

.. code-block:: bash

   ttl -f hg38.fa -b seqlets.bed \
       -t JASPAR_2024.meme \
       -s 100 -m 1000 -a 100 -c 250 -j -1 > seqlets_annotated.bed


TF-MoDISco motif discovery
--------------------------

TF-MoDISco clusters seqlets into motif patterns. The pipeline runs
this automatically; run it manually like so:

.. code-block:: bash

   modisco motifs \
       -s attributions.ohe.npz \
       -a attributions.attr.npz \
       -n 100000 \
       -o modisco_results.h5

   modisco report \
       -i modisco_results.h5 \
       -o modisco_report/ \
       -s ./

The pipeline's TF-MoDISco step uses 100,000 seqlets by default
(``modisco_motifs_parameters.n_seqlets``).


Motif marginalization
---------------------

To quantify the *causal* effect of an inserted motif on the predicted
profile and counts:

.. code-block:: bash

   cherimoya marginalize -p marginalize_params.json

The output directory contains per-motif plots and a summary report
showing how predictions change when each motif is inserted at the
center of negative (non-peak) backgrounds.

.. note::

   Marginalization requires a motif database in MEME format. JASPAR
   provides such files for many species; the latest as of writing is
   JASPAR 2024.
