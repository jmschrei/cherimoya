Multi-task training
===================

A model can predict several experiments from one sequence, such as an
unstranded ATAC-seq track, a stranded CTCF ChIP-seq pair and a stranded YY1
pair, with one backbone. The setting for this is ``signal_groups``, which also
says whether a single experiment is stranded. This page explains what it does
and gives the settings for three cases: one unstranded experiment, one stranded
experiment, and several experiments of either kind.


What a signal group is
----------------------

A **signal group** is the output channels of one experiment. An unstranded
track is a group of one channel and a ``(+, -)`` pair a group of two.
``signal_groups`` lists the number of channels in each group:

.. list-table::
   :header-rows: 1
   :widths: 20 15 20 45

   * - ``signal_groups``
     - Profile channels
     - Count predictions
     - Setting
   * - ``[1]``
     - 1
     - 1
     - One unstranded track, such as ATAC-seq. The default.
   * - ``[2]``
     - 2
     - 1
     - One stranded experiment, such as a CTCF ChIP-seq.
   * - ``[1, 2]``
     - 3
     - 2
     - One of each.
   * - ``[1, 2, 2, 1, 2]``
     - 8
     - 5
     - Two unstranded experiments and three stranded pairs.

The strands of a pair share a count prediction because the number of reads of an
experiment at a locus is one number.

From Python, give ``signal_groups`` to :class:`~cherimoya.Cherimoya`. The
commands take the groups from the ``signals`` list, where a string is a group of
one track and a nested list is a group of several:

.. code-block:: json

   {
     "signals": [
       "k562_atac.bw",
       ["ctcf_k562.+.bw", "ctcf_k562.-.bw"]
     ]
   }

A stranded pair has to be nested. ``["ctcf.+.bw", "ctcf.-.bw"]`` is two
unstranded groups, whose channels would stay in place when an example is reverse
complemented.


One unstranded experiment
-------------------------

For ATAC-seq, DNase-seq, MNase-seq, or ChIP-seq with the strands pooled. The
model is the default one, with a profile of shape ``(N, 1, out_window)`` and
counts of shape ``(N, 1)``.

A ``fit`` JSON, from bigWigs:

.. code-block:: json

   {
     "name": "atac_k562",
     "sequences": "hg38.fa",
     "loci": "k562_atac_peaks.narrowPeak",
     "negatives": "k562_atac_negatives.bed",
     "signals": ["k562_atac.bw"],
     "controls": null
   }

A ``pipeline`` JSON, from a BAM:

.. code-block:: json

   {
     "name": "atac_k562",
     "sequences": "hg38.fa",
     "loci": null,
     "negatives": null,
     "signals": ["k562_atac.bam"],
     "controls": null,
     "preprocessing_parameters": {
       "unstranded": true,
       "paired_end": true,
       "pos_shift": 4,
       "neg_shift": -4
     }
   }


One stranded experiment
-----------------------

For TF ChIP-seq, PRO-seq, GRO-seq, CAGE and other assays whose strands differ.
The profile has shape ``(N, 2, out_window)``, the ``+`` strand first, and the
counts ``(N, 1)``.

.. code-block:: python

   from cherimoya import Cherimoya

   model = Cherimoya(
       signal_groups=[2],            # one stranded (+, -) pair
       n_control_tracks=2,           # a stranded input control
   )

A ``fit`` JSON, from bigWigs:

.. code-block:: json

   {
     "name": "ctcf_k562",
     "sequences": "hg38.fa",
     "loci": "ctcf_k562_peaks.narrowPeak",
     "negatives": "ctcf_k562_negatives.bed",
     "signals": [["ctcf_k562.+.bw", "ctcf_k562.-.bw"]],
     "controls": [["input_k562.+.bw", "input_k562.-.bw"]]
   }

A ``pipeline`` JSON, from BAMs. As ``unstranded`` is ``false``, the reads become
a ``+`` / ``-`` pair of bigWigs, which the pipeline groups itself:

.. code-block:: json

   {
     "name": "ctcf_k562",
     "sequences": "hg38.fa",
     "loci": null,
     "negatives": null,
     "signals": ["ctcf_k562.bam"],
     "controls": ["input_k562.bam"],
     "preprocessing_parameters": {
       "unstranded": false
     }
   }


Several experiments
-------------------

For a model that shares one backbone between experiments, such as a panel of TFs
with an accessibility track. For ATAC-seq and two stranded TFs, the profile has
shape ``(N, 5, out_window)`` and the counts ``(N, 3)``:

.. code-block:: python

   from cherimoya import Cherimoya

   model = Cherimoya(signal_groups=[1, 2, 2])

.. code-block:: json

   {
     "name": "atac_ctcf_yy1_k562",
     "sequences": "hg38.fa",
     "loci": "joint_peaks.narrowPeak",
     "negatives": "joint_negatives.bed",
     "signals": [
       "k562_atac.bw",
       ["ctcf_k562.+.bw", "ctcf_k562.-.bw"],
       ["yy1_k562.+.bw", "yy1_k562.-.bw"]
     ],
     "controls": null
   }

The outputs are in the order of ``signals``: channel 0 and count 0 are ATAC,
channels 1-2 and count 1 are CTCF, and channels 3-4 and count 2 are YY1.

.. admonition:: Several experiments from BAMs
   :class: note

   The pipeline merges all of the files of reads it is given into one
   experiment, with one set of ``preprocessing_parameters``. For a model of
   several, make the bigWigs of each first, by running ``figwig bam2bw`` or the
   pipeline on each, and then give the bigWigs and a file of joint peaks to
   ``cherimoya fit`` or ``cherimoya pipeline``.

**Attributing one experiment.** The wrappers and the analysis functions take the
index of a group, and so does the ``group`` key of ``cherimoya attribute``, whose
default is 0. Without a group, :class:`~cherimoya.LogCountWrapper` returns every
count and :class:`~cherimoya.ProfileWrapper` combines all of the channels into
one number.

.. code-block:: python

   from cherimoya import ControlWrapper, LogCountWrapper, ProfileWrapper

   ctcf_counts = LogCountWrapper(ControlWrapper(model), group=1)
   ctcf_profile = ProfileWrapper(ControlWrapper(model), group=1)


.. _figwig-signals:

Signals from a figwig file
--------------------------

A `figwig <https://github.com/jmschrei/figwig>`_ file holds many tracks,
such as every experiment of an atlas, and ``figwig bam2fw`` writes one
from BAM or fragment files. ``signals`` and ``controls`` take figwig
files wherever they take bigWigs, and the two can be mixed:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - ``signals``
     - Groups
   * - ``["atlas.fw"]``
     - Every track in the file, in the file's order. Each track is an
       unstranded group, except that a ``+`` track followed by its ``-``
       track is one stranded pair when the file records their strands,
       as ``figwig bam2fw`` does without ``-u``.
   * - ``[["ctcf.fw"]]``
     - Every track in the file, in one group.
   * - ``["atlas.fw#atac", ["atlas.fw#ctcf.+", "atlas.fw#ctcf.-"]]``
     - The named tracks, grouped as bigWigs would be.

``cherimoya.io.normalize_signal_groups(signals)`` lists the tracks and the
groups. A file with a stranded track that is not beside its pair raises a
``ValueError``; name its tracks to group them.

A figwig file records the dtype of each track, so training can hold read counts
in less memory than those of bigWigs without being told; see ``signal_dtype`` in
:doc:`cli`.


How signal groups affect training
---------------------------------

**Reverse-complement augmentation.** When an example is reverse complemented, its
signal is reversed along the length, and the channels are reversed within each
group. The one channel of an unstranded group stays in place, the strands of a
pair swap, and groups never exchange channels.
:func:`cherimoya.io.channel_permutation_from_groups` gives this permutation. The
order of the count predictions does not change.

**Loss.** Each group contributes one profile loss and one count loss with learned
weights of its own, so a stranded pair does not count twice; see
:ref:`the loss <loss-design>`.

**Measures and model selection.** The measures of the log are means over the
groups, and the checkpoint is chosen by the mean count Pearson. Look at
``{name}.detailed.log``, which has columns for each group, to see whether one
experiment fails while the others train well. The columns are described under
:ref:`the logs <fit-logs>`, and the file of ``cherimoya evaluate``, with a row
per group, under :ref:`evaluate <cli-evaluate>`.

**Outliers.** A peak is left out of the training set when its count in *any*
group is more than 1.2 times the 99th percentile of that group. A threshold per
group keeps an experiment with large counts from hiding the outliers of the
others. Each group can remove its own peaks, so a model of many groups can lose
many; ``verbose`` prints how many were filtered.
