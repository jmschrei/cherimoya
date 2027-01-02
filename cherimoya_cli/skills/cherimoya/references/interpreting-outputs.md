# Reading the outputs

`{name}` is the `-n` of `pipeline-json`.

## Is the model good?

Read `{name}.test.performance.tsv`. Its chromosomes (`test_chroms`) took no part in
training or in choosing the checkpoint. `{name}.validation.performance.tsv` has the
same columns for the chromosomes that chose it, so it is optimistic. Each file has
one row per signal group.

| Column | Meaning |
|---|---|
| `count_pearson`, `count_spearman`, `count_mse` | predicted and measured log counts, across peaks |
| `profile_pearson`, `profile_spearman`, `profile_jsd`, `profile_mnll` | the shape of the signal within a peak; for the last two, lower is better |
| `all_count_pearson`, `all_count_spearman`, `all_count_mse` | the count measures over peaks and negatives |
| `auroc`, `auprc` | how well predicted counts separate peaks from negatives |

The last five are `nan` without negatives. Compare `auprc` only between runs with
the same negatives.

Start with `count_pearson`. Rough guides from the
[docs](https://cherimoya.readthedocs.io/en/latest/tutorials/python_api.html#interpreting-the-metrics):

| Measure | Usable | Strong |
|---|---|---|
| `count_pearson` | at least 0.5 | at least 0.7 |
| `profile_pearson` | at least 0.3 | at least 0.5 |
| `profile_jsd` | at most 0.5 | at most 0.3 |

`count_pearson` depends on how widely peak heights vary, so do not rank experiments
by it. Near zero is a setup problem: `references/troubleshooting.md`, *Count Pearson
is near zero*.

## Checkpoints

- `{name}.torch`: the epoch with the best validation count Pearson. Use this one.
- `{name}.final.torch`: the last epoch.

Both hold the moving average (EMA) of the weights, not the weights being trained.
A loaded model therefore matches the validation columns of `{name}.log`, which are
measured with the EMA, and not the training loss.

## Training logs

`{name}.log` has one row per epoch. `Saved?` marks each epoch that improved the
validation count Pearson; `{name}.torch` is the last of them. If the last epochs are
still improving, a longer run may help. `{name}.detailed.log` adds columns for each
signal group.

## What did the model learn?

| File | Content |
|---|---|
| `{name}.attributions.ohe.npz` | one-hot sequences, the central 400 bp of each peak |
| `{name}.attributions.attr.npz` | hypothetical attributions of the same shape; multiply by the sequences for the importance of each base |
| `{name}.attributions.idxs.npy` | which peaks on the attributed chromosomes were kept; those with an N are dropped |
| `{name}.seqlets.bed` | short stretches with high attribution, in genome coordinates |
| `{name}.seqlets_annotated.bed` | the seqlets with their closest known motif |
| `{name}.motif_seqlet_count.tsv` | the number of seqlets per motif |
| `{name}_modisco/` | the TF-MoDISco report of recurring motifs, in HTML. Show the user this first. |
| `{name}_modisco_results.h5` | the TF-MoDISco patterns |
| `{name}_marginalize/` | an HTML report of the response to each known motif inserted into background sequences |

The arrays in the `.npz` files are under the key `arr_0`. TF-MoDISco finds its own
seqlets in the attributions and does not read `{name}.seqlets.bed`.

## Settings of each step

`{name}.fit.json`, `{name}.attribute.json`, `{name}.seqlets.json`,
`{name}.marginalize.json`, and `{name}.validation.evaluate.json` and
`{name}.test.evaluate.json`, which `fit` writes. Each can be run again with its
subcommand.
