# Analyzing a Cherimoya model with tangermeme

Post-training analysis — attributions via DeepLIFT/SHAP (`deep_lift_shap`,
which `cherimoya attribute` runs by default and which needs
`attribution_ops()` registered — see below) or saturation mutagenesis (ISM), marginalization,
variant-effect scoring, and sequence design — lives in **tangermeme**, not
Cherimoya. Cherimoya's only job is to expose the right single tensor from its
`(profile, log-count)` output.

**If a `tangermeme` skill is available, invoke it for the actual analysis.**
This file covers only the Cherimoya-specific step — choosing and applying the
output wrapper — and does not duplicate tangermeme's API. Read the tangermeme
skill/docs for the analysis call; don't guess its signature.

## The wrappers (from `cherimoya`)

tangermeme's tools expect a model returning a **single tensor**, but Cherimoya
returns `(profile, log-count)`. Pick the wrapper for what you want to attribute
or optimize:

| Wrapper | Returns | Use for |
|---|---|---|
| `ProfileWrapper` | scalar per example from profile logits (weighted softmax) | profile **shape** |
| `NegativeEntropyWrapper` | `sum(p * log(p))` of the profile's softmax | how **peaked** the profile is |
| `LogCountWrapper` | the log-count prediction | **total signal** (counts) at a locus |
| `ExpectedCountsWrapper` | expected reads per base pair | per-position expected counts |
| `ControlWrapper` | raw `(profile, log-count)`, synthesizing a zero control if needed | the **inner** wrapper for control-trained models |

**`LogCountWrapper` (counts) is the recommended default; use `ProfileWrapper`
when you care about profile shape.** `ControlWrapper` is the inner layer the
profile/count wrappers sit on: for a control-trained model whose analysis tool
passes only a sequence, it supplies a zero control of the right
shape/dtype/device automatically. For a model with no controls it's a
pass-through, so wrapping is always safe.

For a multi-group model (`signal_groups` with more than one entry),
`LogCountWrapper` returns every group's count and `ProfileWrapper` softmaxes
all groups together. Pass `group=i` to either one to attribute group `i` alone;
`cherimoya attribute` takes the same index as `group` (default `0`). tangermeme's
`deep_lift_shap` attributes output `target=0` of whatever it is given, so an
unselected multi-group `LogCountWrapper` silently attributes group 0 only.

## Pattern

```python
from cherimoya import Cherimoya
from cherimoya import ControlWrapper
from cherimoya import LogCountWrapper

model = Cherimoya.load("my_run.torch", device="cuda")
model = model.eval()

# Attribute the counts (usual default); ControlWrapper handles a
# control-trained model transparently. Swap in ProfileWrapper for shape.
wrapper = LogCountWrapper(ControlWrapper(model))

# Hand `wrapper` to tangermeme (saturation_mutagenesis, deep_lift_shap,
# variant effect, ledidi design, ...).
```

## DeepLIFT/SHAP: use `cherimoya.deep_lift_shap.deep_lift_shap`

For DeepLIFT/SHAP of a Cherimoya model, call Cherimoya's own function. It takes
the model itself, wraps it as above, registers `attribution_ops()`, and takes a
fast path where it applies, for every `output`:

```python
from cherimoya.deep_lift_shap import deep_lift_shap

X_attr = deep_lift_shap(model, X, output="logcounts", group=0,
    hypothetical=True, random_state=0)   # or "profile", "negative_entropy"
```

For PISA, the DeepLIFT/SHAP attributions of every profile position, call
`cherimoya.pisa.pisa` the same way. It attributes one profile channel's logits
(`channel`, an index into the `sum(signal_groups)` channels) and also has a fast
path. The result is `(n, out_length, 4, length)`, 34 MB per 2,114 bp sequence
with a 9-layer model:

```python
from cherimoya.pisa import pisa

X_pisa = pisa(model, X, channel=0, random_state=0)
```

For saturation mutagenesis (ISM), call
`cherimoya.saturation_mutagenesis.saturation_mutagenesis`, which also takes the
model itself. Its fast path runs the model once per sequence and approximates
part of what each edit changes. It is used when it is faster than the default
path on the first sequence and agrees with it. `fast=False` always runs
tangermeme's function, as `cherimoya attribute` does:

```python
from cherimoya.saturation_mutagenesis import saturation_mutagenesis

X_ism = saturation_mutagenesis(model, X, output="logcounts", group=0,
    hypothetical=True)   # or "profile", "negative_entropy"
```

For the effects of variants on the log-counts, call
`cherimoya.variant_effect.variant_effect`, with a VCF or a DataFrame with the
columns CHROM, POS, REF and ALT, and a FASTA file. For at least 12,288 variants
on a GPU it can take a fast path, which is an approximation and is checked on a
sample. `fast=False` always predicts both alleles of every variant. An insertion
or deletion keeps both flanks, so its effect differs from one computed on the
sequences of tangermeme's `extract_variants`, which keep their length:

```python
from cherimoya.variant_effect import variant_effect

effects, kept = variant_effect(model, "variants.vcf", "hg38.fa", group=0)
```

Calling tangermeme's functions directly is still right for the rest (effects on
the profile, design). Those that run DeepLIFT need the rule below.

## tangermeme's DeepLIFT needs `attribution_ops()` registered

ISM needs nothing. `deep_lift_shap` does: it corrects the module types it knows
and silently treats the rest as linear, and `FusedDilatedConvNorm` is neither
known nor linear. Without its rule the attributions carry no guarantee that they
sum to the change in the prediction. Always pass `attribution_ops()`:

```python
from tangermeme.deep_lift_shap import deep_lift_shap
from cherimoya.deep_lift_shap import attribution_ops

X_attr = deep_lift_shap(wrapper, X, references=references,
    additional_nonlinear_ops=attribution_ops())
```

Two more things it needs. Load the model with `compile=False` — DeepLIFT's
backward hooks replace gradients, which Inductor cannot trace, so a compiled
model graph-breaks and runs slightly slower for the same answer. And
`attribution_ops()` requires `tangermeme >= 1.7.0`.

Do not add `_ProfileLogitScaling: _nonlinear` to the dictionary, as bpnet-lite
code does for its own profile wrapper. The profile head's softmax and product
already have tangermeme rules, and a rule on the module holding them takes their
place with an elementwise rule that cannot represent the softmax (issue #83).

One GPU caveat: the convergence delta is not a reliable check there. On a
small model it can land three orders of magnitude higher in some processes than
in others without the attributions moving, and a model with no Cherimoya
kernel in it does the same. Validate on CPU, or against a model rewritten with
`torch.nn.LayerNorm`, rather than trusting a GPU delta. The wrong first
backward per `(n_filters, length)` (jmschrei/cherimoya#50) is fixed, so no
warm-up backward is needed.

## What lives where

- **Cherimoya** — the model and the four wrappers above. Use these, not
  bpnet-lite's.
- **tangermeme** — `predict`, `saturation_mutagenesis`, `deep_lift_shap`,
  `variant_effect`, `ersatz` (motif insertion), `seqlet.recursive_seqlets`,
  `io.extract_loci`, MEME/bigWig/VCF loaders, plotting. Don't reimplement.
- **ledidi** — gradient-based sequence design against a wrapped model, when the
  user wants to *design* rather than *analyze*.

The CLI already wires these for the standard flow (`attribute`, `seqlets`,
`marginalize` in `references/cli-training-pipeline.md`). Reach for tangermeme
directly only for something the pipeline doesn't do — a custom attribution
target, variant scoring, or bespoke design objective.
