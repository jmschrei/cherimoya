# Terms

Plain definitions for explaining a run. The
[glossary](https://cherimoya.readthedocs.io/en/latest/glossary.html) has more.

**Sequence-to-function model.** Takes a stretch of DNA and predicts an assay's
signal over it. The patterns it learns are candidates for what drives the signal.

**Profile and counts.** The two predictions. The profile is the shape of the signal
at each base of the output window. The counts are the total in the window, as
`log(count + 1)`. A model can be good at one and poor at the other.

**Peaks.** Regions where the assay shows enrichment, the positive examples.

**Negatives.** Background regions with the GC content of the peaks. They teach the
model what no signal looks like.

**Controls.** Unenriched reads, such as the input or IgG of a ChIP-seq experiment.
They show the model the background, so the rest is explained by sequence.

**Strandedness.** Some assays give a `+` and a `-` track, and others one track.

**Signal group.** The tracks that share one count prediction: one unstranded track,
or a stranded pair. A model with several groups is multi-task.

**Held-out chromosomes.** Chromosomes kept out of training. The validation ones
choose the checkpoint, and the test ones give the score to report.

**Step, epoch, batch.** A step updates the model on one batch of examples. An epoch
is one pass over the peaks, so its number of steps depends on how many there are.

**EMA.** An exponential moving average of the weights over training. It is what is
validated and saved.

**Reverse-complement augmentation.** Training also shows the other strand of
sequences. A stranded pair of tracks is then swapped.

**Attribution.** A score for how much each base matters to a prediction.
DeepLIFT/SHAP compares a sequence with shuffled versions of it. Saturation
mutagenesis (ISM) changes every base in turn. PISA gives a score per base for each
position of the profile.

**Seqlet.** A short stretch with high attribution, such as one binding site.

**Motif.** A recurring pattern, such as the site of a transcription factor.
TF-MoDISco finds motifs in the attributions. tomtom-lite matches seqlets to a
database of known ones.

**Marginalization.** Inserting a motif into background sequences and measuring how
the prediction changes.

**Seed (`random_state`).** Fixes the initial weights and the order of the examples.
