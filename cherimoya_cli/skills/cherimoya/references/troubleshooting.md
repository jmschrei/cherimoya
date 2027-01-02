# Troubleshooting

More detail: <https://cherimoya.readthedocs.io/en/latest/troubleshooting.html>.

## The pipeline stops before the first step

| Message | Do |
|---|---|
| `Pipeline cannot start; the following inputs are missing` | Correct each path. If a step should make the file, such as called peaks, set the key to `null`. |
| `No locus of ... is on the chromosomes of ...` | Set the key it names. The defaults are hg38's: `references/cli-training-pipeline.md`, *Another genome*. |
| `... has loci on ..., which ... does not have` | The peaks and the FASTA name chromosomes differently or are from different genomes. |
| `` `loci` is null, so MACS3 would call the peaks `` | Give the peaks. MACS3 reads only local files of reads. |
| `... share ... Give each chromosome to at most one split` | Remove the overlap between the three lists. |
| `PyTorch finds no GPU` | Run on a machine with a GPU, or set `device` to `"cpu"`. Warn that training on a CPU is impractically slow. |
| `The pipeline runs ..., which is not installed` | Install that program in the same environment. |

## A JSON key is rejected or ignored

- `Must provide value for '...'`: add the key. Use `null` if the pipeline should
  produce it.
- `... is not a setting and has no effect`: the key is misspelled or in the wrong
  section. The warning suggests a fix.
- `must be a number without quotes`: remove the quotes.

## A warning asks about the genome build

`Are they for the same genome build?` means that a bigWig and the FASTA disagree on
the length of a chromosome. Stop and find the right genome.

## CUDA out of memory

**In training.** Lower `fit_parameters.batch_size` (64, 32, 16), then set
`fit_parameters.dtype` to `"bfloat16"`, then use more GPUs. A smaller
`fit_parameters.n_filters` changes the model, so ask first. The defaults fit on a
16 GB GPU, so check whether another job is using it.

**In attribution.** Lower `attribute_parameters.batch_size` (64, 32, 16), which
hardly changes the attributions. It counts pairs of a sequence and a shuffled
reference. Large jobs take a fast path that sets its own batch size from the free
memory, but the first four sequences and any fallback use this one.

## Errors with several GPUs

| Message | Do |
|---|---|
| `batch_size (64) must be divisible by the number of devices (3)` | Change one of them. |
| `is not compatible with an interactive environment` | Start it from a terminal or a script, not a notebook. |
| `--ntasks-per-node=1` `does not match` | Under SLURM, request one task per GPU and use `srun cherimoya fit`. |

## The training set has N examples, fewer than one batch

Lower `batch_size` or add peaks.

## Training diverged

`Training diverged: the model predicts NaN or infinite counts after epoch N`.
`{name}.torch` holds the best epoch before it, if there was one.

If `resume` is on, delete `{name}.resume.ckpt` before changing any setting.

1. Check the signal and the controls for NaN, infinite or extreme values.
2. If `dtype` is `"float16"`, whose largest value is 65,504, use `"bfloat16"` or
   `"float32"`.
3. Lower `muon_lr` and `adam_lr`.

## A resumed run is refused

`The resume file was written by a run with different settings` lists what changed.
Change it back, or delete `{name}.resume.ckpt` to start over.

## Count Pearson is near zero

1. **Controls are missing.** A model trained with controls has to be evaluated with
   the same `controls`.
2. **The files do not match.** Check the genome build, the assay's strandedness and
   that the peaks belong to this signal. Look at a few peaks in a genome browser.
3. **Few validation peaks.** `fit` prints `Validation Set Size` with `verbose`.
4. **The signal is weak.** Train on a known good experiment, such as CTCF in K562
   from ENCODE. If that works, the data is the problem.

## The dataset is small

| Peaks | Expect |
|---|---|
| under 2,000 | underfitting; pool related experiments |
| 2,000 to 10,000 | workable; lower `n_filters` to 48 to 64 |
| over 10,000 | the defaults |
| over 50,000 | larger models (`n_filters` 192 or 256) are worth trying |

Under about 50 reads per peak, the profile measures are mostly noise. Pool the
replicates before calling peaks.

## MACS3 is slow or finds no peaks

A large BAM can take about 10 minutes. If the peak file is empty, raise
`preprocessing_parameters.callpeaks_q` to 0.1 or 0.5. If the format was detected
wrongly, set `preprocessing_parameters.callpeaks_format`, such as `"BAMPE"`.

## A remote BAM cannot be opened

`Could not open alignment file`. The server has to support range requests, and
private buckets need credentials (`AWS_*`, or `GCS_OAUTH_TOKEN` for `gs://`).
Otherwise download the file. What can be remote: `references/input-files.md`,
*Remote files*.

## Convergence deltas too high

DeepLIFT/SHAP attributions should add up to the change in the prediction. The
warning lists by how much they miss, in units of the prediction. If a tangermeme
function was called directly, pass `additional_nonlinear_ops=attribution_ops()`:
`references/using-tangermeme.md`, *Calling tangermeme directly*. Otherwise compare
the deltas with the size of the predictions.

## A fast path was not used

`... is using the default path because the fast path ...` or `variant_effect is
using the exact path` is a warning, not an error. The slower path gave the results.

## The first step or prediction is slow

Triton and `torch.compile` are choosing and compiling kernels. Later calls are fast.

## torch.compile or CUDA graph error

A traceback through `torch._dynamo` or `torch._inductor`, or `accessing tensor output
of CUDAGraphs that has been overwritten`. In Python, load with `compile=False`. In a
JSON, set `compile` to `false`, for a pipeline at the top level. The predictions
agree to rounding.

## Cherimoya.load rejects a checkpoint

`KeyError: 'config'` or `Weights only load failed`. Look at the file's name first:

- `{name}.resume.ckpt` is not a model. It is there because a run has not finished: run
  the same `cherimoya fit` again to continue it, or load `{name}.torch`, the best epoch
  so far.
- Otherwise it was saved with `torch.save(model, ...)`, which cannot be loaded. Retrain
  the model.

## Stranded predictions are almost all on one strand

The model was trained before version 0.2.0. Retrain it.
