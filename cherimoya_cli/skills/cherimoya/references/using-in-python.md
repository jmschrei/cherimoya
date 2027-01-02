# Using Cherimoya from Python

## Public API

- From `cherimoya`: `Cherimoya`, `CheriBlock`, `EMA`, and the wrappers
  `ControlWrapper`, `ProfileWrapper`, `NegativeEntropyWrapper`, `LogCountWrapper` and
  `ExpectedCountsWrapper`.
- Training: `cherimoya.training.fit`, `cherimoya.training.CherimoyaModule`, and from
  `cherimoya.io`, `PeakGenerator`, `PeakNegativeSampler` and `ShardedEpochSampler`.
- Analysis: `references/using-tangermeme.md`.

Other modules and names with an underscore can change in any version. The full list is
in the [docs](https://cherimoya.readthedocs.io/en/latest/development.html#public-vs-private-api).

## Load and predict

```python
import torch
from cherimoya import Cherimoya

model = Cherimoya.load("my_run.torch", device="cuda", compile=False).eval()

with torch.no_grad():
    y_profile, y_counts = model(X.float().cuda())    # X: one-hot, (n, 4, 2114)
```

- `y_profile` is `(n, sum(signal_groups), 1000)`, logits rather than probabilities.
  `y_counts` is `(n, len(signal_groups))`, `log(count + 1)`.
- For expected reads at each base, use `ExpectedCountsWrapper(model)`.
- A model trained with controls takes `model(X, X_ctl)`. `ControlWrapper(model)`
  supplies zeros when there are none.
- Turn gradients off with `torch.no_grad()`. `.eval()` alone does not, and the
  prediction kernel then does not run.
- For many sequences, use `tangermeme.predict.predict(model, X, batch_size=512)`,
  which batches them and returns the results on the CPU.
- `tangermeme.io.extract_loci` makes `X` from a FASTA and a BED file, in int8, which
  the model itself does not take. `predict` and the analysis functions do.

`Cherimoya.load` puts the model on the CPU unless `device` is given. `{name}.torch` is
the checkpoint to load: `references/interpreting-outputs.md`, *Checkpoints*. A
checkpoint may not load in another version, so record the version that trained it.

## Compiling

| Use | Load with |
|---|---|
| notebooks, small jobs, attributions | `compile=False` |
| predictions for many sequences | the default, `compile_mode="max-autotune"` |
| the default raises a CUDA graph error | `compile_mode="max-autotune-no-cudagraphs"` |

The predictions agree to rounding, and all use the same Triton kernels. The first
compiled call is slow.

`compile` and `compile_mode` are also keys of the `fit`, `evaluate` and `marginalize`
JSONs and of the top level of a pipeline's. `attribute` has its own `compile`, which
is `false` and applies to saturation mutagenesis only.

## Create a model

```python
model = Cherimoya(n_filters=128, n_layers=9, signal_groups=[1], name="my_run",
    random_state=0)
```

| `signal_groups` | Model |
|---|---|
| `[1]` | one unstranded track |
| `[2]` | a stranded pair that shares a count |
| `[1, 2]` | both, with two counts |

`n_control_tracks` is the number of control tracks. `model.save(path)` writes a file
for `Cherimoya.load`. Do not use `torch.save(model, path)`.

## Train

Prefer `cherimoya fit` unless the user needs custom data or training.
`cherimoya.training.fit` writes the same checkpoints and logs, at `model.name`:

```python
from cherimoya.io import PeakGenerator
from cherimoya.training import fit
from tangermeme.io import extract_loci

# `fit` takes the dataset inside the loader.
training_data = PeakGenerator(peaks="peaks.bed", negatives="negatives.bed",
    sequences="genome.fa", signals=["signal.bw"], chroms=["chr2", "chr4"],
    random_state=0).dataset

X_valid, y_valid = extract_loci(loci="peaks.bed", sequences="genome.fa",
    signals=["signal.bw"], chroms=["chr8"], in_window=2114, out_window=1000,
    ignore=list("QWERYUIOPSDFHJKLZXVBNM"))

steps = -(-len(training_data) // 64)    # per epoch
trainer = fit(model, training_data, X_valid, y_valid, max_epochs=20,
    batch_size=64, n_warmup_steps=2 * steps, n_decay_steps=18 * steps,
    verbose=True)

trainer.checkpoint_callback.best_model_score    # validation count Pearson
```

- The two step counts give the schedule of `cherimoya fit`. The defaults have no
  warmup. `cherimoya fit` also trains for at least 20,000 steps.
- Give `extract_loci` a flat list of files, even for a stranded pair.
- With controls, pass `controls` to `PeakGenerator` and `X_ctl_valid` to `fit`.
- To score negatives too, append them to `X_valid` and `y_valid` and pass
  `labels_valid`, 1 for a peak and 0 for a negative.
- Afterwards `model` holds the EMA weights and is on the CPU.
- With `devices` above 1, the script is run again from the top for each GPU. Give
  `PeakGenerator` an integer `random_state`, and put what follows training under
  `if trainer.is_global_zero:`. The rules in `references/cli-training-pipeline.md`,
  *Several GPUs*, apply.

To change the training itself, start from `CherimoyaModule`, which takes the learning
rates, weight decays, `loss_weights` and `ema_decay`:
[reference](https://cherimoya.readthedocs.io/en/latest/api/training.html).
