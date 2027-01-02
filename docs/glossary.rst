Glossary
========

Terms as this documentation uses them.


Sequence-to-function (S2F) model
   A neural network that takes a DNA sequence and predicts the result of an
   experiment, such as the read coverage of a sequencing assay, at each base
   or over the whole sequence. Cherimoya is an S2F model.

One-hot encoded DNA
   A DNA sequence of length ``L`` as a ``(4, L)`` tensor, with a row for each
   of A, C, G and T. An ``N`` is all zeros. ``tangermeme.utils.one_hot_encode``
   makes it from a string and ``tangermeme.io.extract_loci`` from a FASTA and
   a BED file.

Profile and counts
   The two predictions of the model. The **profile** is a logit for each
   output position, and its softmax is where the reads fall. The **counts**
   are the log of the number of reads in the window, one value per signal
   group.

Signal group
   The output channels of one experiment: one for an unstranded track such as
   ATAC-seq, or two for a ``(+, -)`` pair, whose strands share a count
   prediction. ``signal_groups=[1, 2]`` is one of each. See
   :doc:`multi_task`.

Input window, output window and trimming
   The model reads a longer sequence (``in_window``, 2114 bp by default) than
   it predicts (``out_window``, 1000 bp). The **trimming** is the difference on
   each side, 557 bp, which gives the output positions their context.

Receptive field
   The input positions that can influence one output position through the
   convolutions, 1117 bp for the default model; see :doc:`architecture`.

Saturation mutagenesis (in silico)
   Predicting the effect of every single-base substitution in a region. The
   result is a score for each of the four bases at each position. See
   :doc:`tutorials/attribution`.

DeepLIFT/SHAP
   An attribution method that compares a sequence with reference sequences,
   here dinucleotide shuffles of it, and spreads the difference in the
   prediction over the bases. The scores should sum to that difference, and
   what they miss is the *convergence delta*. It needs one forward and
   backward pass per reference whatever the length of the sequence.
   :func:`cherimoya.deep_lift_shap.deep_lift_shap` computes it, and
   ``cherimoya attribute`` calls that by default.

PISA
   Attributing each position of the predicted profile on its own, which gives
   a score for every pair of an output and an input position. See
   :func:`cherimoya.pisa.pisa`.

Hypothetical vs actual importance
   *Hypothetical* attributions give a score to every base that could be at a
   position, ``(4, L)`` per example. *Actual* ones are the score of the base
   that is there: the hypothetical ones times the one-hot encoding, summed over
   the bases.

Seqlet
   A short stretch with high attributions. The pipeline calls them with
   ``tangermeme.seqlet.recursive_seqlets`` and annotates them with tomtom-lite.
   TF-MoDISco finds its own from the attributions.

TF-MoDISco
   *Transcription Factor MOtif Discovery from Importance SCOres.* An
   algorithm that clusters seqlets into recurring patterns, which are the
   motifs the model has learned.

tomtom-lite (``ttl``)
   A tool that matches sequences to the motifs of a database. It is a fast
   reimplementation of Tomtom, and comes with tangermeme.

Marginalization
   Inserting a motif into the center of background sequences and measuring how
   the predictions change.

MEME format
   The text format of the MEME suite for motif databases, in which JASPAR also
   publishes its motifs.

GC-matched negatives
   Regions outside of the peaks with the same distribution of GC content.
   Training on some of them keeps the model from telling peaks from
   background by GC content alone.

Muon optimizer
   An optimizer for matrices that orthogonalizes each update. Cherimoya trains
   the projections of its blocks with it; see :doc:`architecture`.

Kendall-Gal uncertainty weighting
   A way to balance several losses with a learned weight for each. Cherimoya
   learns one for the profile loss and one for the count loss of each signal
   group, ``lw0`` and ``lw1``; see :doc:`architecture`.

EMA (exponential moving average)
   A second copy of the parameters that each step moves a little (0.1% by
   default) towards the ones being trained. It is what validation uses and what
   is saved.

DDP (distributed data parallel)
   PyTorch's way of training on several GPUs. Each has a process with a copy of
   the model and takes a part of every batch, and the gradients are averaged.
   See :ref:`training on several devices <cli-several-devices>`.

Global batch size
   The examples per optimizer step over all GPUs, which is what ``batch_size``
   means in Cherimoya.

Tn5 transposase / +4 / −4 shift
   Tn5, the enzyme of ATAC-seq, leaves reads that start to the side of the
   center of the cut. Shifting + strand reads by +4 bp and - strand reads by
   -4 bp (``-ps 4 -ns -4``) lines the strands up. See :doc:`recipes/atacseq`.

figwig (``figwig bam2bw``)
   The package that reads bigWig and figwig files and converts reads to
   bigWigs; see :doc:`tutorials/cli_pipeline`.
