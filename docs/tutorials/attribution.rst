Attribution and Motif Analysis
==============================

Attributions say how much each base of a sequence contributes to a prediction,
which shows the binding sites that a model relies on. This page covers how to
compute them, how to find motifs in them, and when the fast paths run and how
close they are. To score variants, see :doc:`variant_effect`.

There are three functions, each of which takes the model itself:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Function
     - What it computes
   * - :func:`cherimoya.deep_lift_shap.deep_lift_shap`
     - DeepLIFT/SHAP: the difference between the predictions for a sequence and
       for shuffles of it, spread over the bases. Start here.
   * - :func:`cherimoya.pisa.pisa`
     - The same for every position of the profile on its own.
   * - :func:`cherimoya.saturation_mutagenesis.saturation_mutagenesis`
     - The change in the prediction with every single-base substitution.


Computing attributions (CLI)
----------------------------

.. code-block:: bash

   cherimoya attribute -p attribute_params.json

.. code-block:: json

   {
       "model": "my_model.torch",
       "sequences": "hg38.fa",
       "loci": "peaks.narrowPeak",
       "chroms": ["chr2", "chr4", "chr5"],
       "output": "logcounts",
       "group": 0,
       "ohe_filename": "attributions.ohe.npz",
       "attr_filename": "attributions.attr.npz",
       "idx_filename": "attributions.idx.npy"
   }

``output`` is what to attribute: the total predicted log-counts
(``"logcounts"``), which suits most analyses, the shape of the profile
(``"profile"``), or how peaked the profile is (``"negative_entropy"``).
``group`` is the signal group of a :doc:`multi-task model <../multi_task>`.
``algorithm`` can be ``"saturation_mutagenesis"`` instead of DeepLIFT/SHAP. The
other keys are in :doc:`../cli`.

The command leaves out loci with an unknown character, uses control tracks of
zeros, and writes the central 400 bp (``attr_window``) of each locus. The files
hold the one-hot encoded sequences and their *hypothetical* attributions, both of
shape ``(n, 4, attr_window)`` under the key ``arr_0``, and a mask of the loci that
were attributed.


Computing attributions (Python)
-------------------------------

This is what ``cherimoya attribute`` does with its defaults, for one-hot encoded
sequences ``X`` of shape ``(n, 4, length)``:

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
       hypothetical=True,
       random_state=0,
   )

   # Keep the central 400 bp of each input sequence.
   mid = X.shape[-1] // 2
   X_attr = X_attr[:, :, mid - 200:mid + 200]

Hypothetical attributions have a score for each of the four bases at each
position, which TF-MoDISco needs. The attributions of the bases that are there
are:

.. code-block:: python

   importance = (X_attr * X[:, :, mid - 200:mid + 200]).sum(dim=1)

To call one of tangermeme's functions on a Cherimoya model instead, wrap the model
as described in :doc:`../api/wrappers` and register the rules of
:func:`~cherimoya.deep_lift_shap.attribution_ops`.


The DeepLIFT/SHAP fast path
---------------------------

:func:`~cherimoya.deep_lift_shap.deep_lift_shap` computes the same attributions
as tangermeme's ``deep_lift_shap``, with its rules, references and seeds, in one
of two ways. The default path is tangermeme's function. The fast path runs each
sequence forward once rather than once per reference, runs the backward pass over
the sequences and not over the references, whose gradients DeepLIFT does not
need, and compiles both passes on a GPU.

**When it is used.** The fast path takes models in float32 without hooks, and
dinucleotide-shuffled references or references that are passed in. Other calls,
calls under ``torch.autocast`` and jobs of four sequences or fewer use the default
path. Otherwise the first four sequences are attributed with the default path and
timed. If the whole job would take less than thirty seconds at that rate it stays
there, because the fast path compiles its passes the first time a process runs
it, which took from 7 to 23 seconds on an H200.

The fast path then attributes every sequence and is compared with the default
path on the first four. If the Pearson correlation of any of them is below 0.9999
or the relative L2 distance above 1e-2, or if the fast path raises an error, a
``RuntimeWarning`` gives the reason and the default path attributes the rest.
``fast=False``, or ``"fast": false`` for ``cherimoya attribute``, always uses the
default path.

**How close it is.** Given the same references, the tests hold the two paths on
the CPU to a relative L2 distance per sequence of 1e-9 in float64 and, for the
log-counts, 1e-5 in float32. On a GPU both paths compute matrix products in TF32,
and neither repeats exactly between processes. On an H200, over 40 peaks with 20
references each, the two paths were a median relative L2 distance of 6.2e-4,
1.2e-4 and 2.5e-4 apart on trained models with 64, 128 and 256 filters, for the
log-counts. For ``"profile"`` and ``"negative_entropy"``, the softmax rules divide
small differences of nearly equal numbers. The fast path computes them in float64,
but the paths can still disagree beyond the check's bounds for a flat profile,
such as an untrained model predicts, and the default path is then used.

**Speed.** In sequence-reference pairs per second, for sequences of 2,114 bp with
20 references each, after the first call and with a ``batch_size`` of 64 on the
default path:

.. list-table::
   :header-rows: 1

   * - Device, model and output
     - fast path
     - default path
   * - H200, 128 filters, 9 layers, log-counts
     - 7,753
     - 986 to 999
   * - RTX 3080, 64 filters, 8 layers, log-counts
     - 3,080
     - 419
   * - The same, profile
     - 2,946
     - 444
   * - The same, negative entropy
     - 2,929
     - 526
   * - CPU with 8 threads, 128 filters, 9 layers, log-counts
     - 12.6
     - 4.6

**Warnings.** Both paths warn when convergence deltas exceed
``warning_threshold``, the fast path once per call and the default path once per
batch. See :doc:`../troubleshooting` for what they mean.


PISA: attributions of every profile position
--------------------------------------------

PISA (pairwise influence by sequence attribution) runs DeepLIFT/SHAP for every
output position, which gives the attributions of the prediction at each position
to every base of the input. :func:`~cherimoya.pisa.pisa` attributes the logits of
one profile channel, before any softmax:

.. code-block:: python

   from cherimoya.pisa import pisa

   model = Cherimoya.load("my_model.torch", device="cuda", compile=False)
   X_attr = pisa(model, X, channel=0, random_state=0)

``X_attr`` has shape ``(n, out_length, 4, length)``, and ``X_attr[i, j]`` holds the
attributions of the logit at input position ``j + model.trimming``. That is 34 MB
per sequence in float32 for 2,114 bp and a 9-layer model. The two strands of a
stranded group are two channels, and so take two calls.

**When the fast path is used.** The conditions, the check and the fallback are
those of the DeepLIFT/SHAP fast path, with the first two sequences in place of
four. The fast path runs each sequence and its references forward once, computes
what the output positions share once, and runs the backward pass of each position
only over the inputs it reaches. On an H200, the first call in a process took 5 to
7 seconds longer than the second with warm compile caches, and 32 to 40 seconds
longer the first time a model's width was compiled.

Its Triton kernels need a GPU of compute capability 8.0 or later and
``torch.backends.cuda.matmul.allow_tf32``, which importing ``cherimoya`` turns on.
Without either, the fast path runs in PyTorch operations, which is slower: with
TF32 off it took 0.29, 0.81 and 2.39 seconds per peak with 64, 128 and 256
filters, to compare with the table below.

**How close it is.** Given the same references, the tests hold the two paths on
the CPU to a relative L2 distance of 1e-9 in float64 and 1e-5 in float32. On an
H200, the two were 9.3e-5 and 9.4e-5 apart for two peaks and a trained 128-filter
model. The median relative L2 distance of each from float64, over 2 peaks with 20
references each:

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

**Speed.** In seconds per peak on an H200, for 2,114 bp, 20 references and 1,000
output positions, after the first call:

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

**Warnings.** In TF32, the deltas of some output positions exceed the default
threshold of 1e-3 on either path. On one peak with 20 references, these were 43 of
20,000 on the fast path and 20 on the default one with a trained 128-filter model,
and 2,325 and 2,019 with a trained 64-filter model.


.. _saturation-mutagenesis:

Saturation mutagenesis instead of DeepLIFT/SHAP
-----------------------------------------------

*In silico* saturation mutagenesis (ISM) predicts the effect of every
substitution. It needs three predictions per position. On one H200 at a batch
size of 8, tangermeme's functions took about 5 ms per sequence for DeepLIFT/SHAP
and 73 ms for ISM of the central 400 bp.
``cherimoya attribute`` with ``"algorithm": "saturation_mutagenesis"`` uses
tangermeme's function. From Python,
:func:`cherimoya.saturation_mutagenesis.saturation_mutagenesis` has a faster path:

.. code-block:: python

   from cherimoya.saturation_mutagenesis import saturation_mutagenesis

   model = Cherimoya.load("my_model.torch", device="cuda")

   mid = X.shape[-1] // 2
   X_attr = saturation_mutagenesis(
       model, X,
       output="logcounts",
       hypothetical=True,
       start=mid - 200, end=mid + 200,   # the positions to edit
   )

**What the fast path does.** It runs the model once on each unedited sequence and
then computes only what each edit changes. An edit reaches a window that grows
with the dilation of every block, and that window is computed in full. As each
block normalizes over the whole sequence, an edit also changes every other
position, but only through a mean and a standard deviation, and there the fast
path uses the first-order effect of the change in those two numbers. The five
percent of a sequence's edits that change them the most are run again in full.
`ContextOnce <https://arxiv.org/abs/2612.37554>`_ (Yang et al., 2026) also
reuses the activations that edited sequences share, with an exact scheme for
convolutional layers.

**How close it is.** The fast path is an approximation. The default path has an
error of its own from rounding, because most edits change a prediction by little
next to the activations that are rounded, and because the blocks multiply in
bfloat16 when predicting on a GPU, in float32 too. The fast path rounds the
differences instead. On an H200, all 6,342 edits of a 2,114 bp sequence were
compared with the same model in float64, for one sequence with each of six trained
128-filter ATAC-seq models. The table has the range, over the models and the three
outputs, of the relative L2 distance between the effects, and of the largest error
of an edit as a fraction of the largest effect:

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

The same for six CATv1 models (128 filters, DNase-seq and ATAC-seq) and six BATv1
models (32 filters, ChIP-seq, stranded, with control tracks of zeros), with 24
peaks and 24 nonpeaks each, as the median and the largest relative L2 distance over
the sequences and the outputs:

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

**How fast it is.** On the six ATAC-seq models, all edits of a sequence took 41 to
51 ms on the fast path, depending on the output, and 131 to 138 ms on the default
path in float32 or 106 to 115 ms in float16, at a batch size of 512. On three of
the BATv1 models they took 22 to 32 ms and 49 to 52 ms in float32. The peak memory
of the fast path was 0.4 GB. The first call on a machine compiles the kernels,
which took about 5 seconds.

Each sequence costs the fast path about 10 ms however few positions are edited, so
the default path is faster for few: below about 100 positions at the default batch
size of 32, and at 512 below about 200 with 128 filters and 600 with 32. A call
with one sequence takes longer because both paths are timed on it, 59 to 103 ms at
a batch size of 32 and 103 to 119 ms at 512 with 128 filters.

**When it is used.** The fast path takes a :class:`~cherimoya.Cherimoya` with
float32 parameters, no hooks and no replaced modules, and sequences without unknown
characters. Both paths run on part of the first sequence, and the faster one is
used if the two agree; the docstring of
:func:`~cherimoya.saturation_mutagenesis.saturation_mutagenesis` gives the bounds.
When they do not agree, a ``RuntimeWarning`` gives the reason and the default path
is used. The choice depends on the timing, so two calls can take different paths
when these are about as fast. ``fast=False`` always gives tangermeme's result.


Identifying seqlets
-------------------

Seqlets are short stretches with high attributions, which tend to be binding
sites. ``cherimoya seqlets -p seqlet_params.json`` calls them in the files of
``cherimoya attribute`` and writes them as a BED file in genomic coordinates. In
Python, with the ``importance`` from above and the defaults of the command:

.. code-block:: python

   from tangermeme.seqlet import recursive_seqlets

   seqlets = recursive_seqlets(
       importance,
       threshold=0.01,
       min_seqlet_len=4,
       max_seqlet_len=25,
       additional_flanks=3,
   )

These have coordinates relative to the examples, which
``tangermeme.utils.example_to_fasta_coords`` converts to genomic ones.


tomtom-lite annotation
----------------------

The pipeline matches each seqlet to a motif database with ``ttl`` (tomtom-lite)
when it is given ``motifs``. The same by hand:

.. code-block:: bash

   ttl -f hg38.fa -b seqlets.bed \
       -t JASPAR_2024.meme \
       -s 100 -m 1000 -a 100 -c 250 -j -1 > seqlets_annotated.bed


TF-MoDISco motif discovery
--------------------------

TF-MoDISco clusters seqlets, which it finds itself, into motifs. The pipeline runs
it on the files of ``cherimoya attribute``. The same by hand:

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

Add ``-m JASPAR_2024.meme`` to the report to compare the motifs with a database.


Motif marginalization
---------------------

To measure how the model responds to a known motif, insert the motif into
background sequences; see :ref:`motif marginalization <marginalization>`.
