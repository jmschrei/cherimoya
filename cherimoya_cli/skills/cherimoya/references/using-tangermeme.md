# Analyzing a trained model

Use Cherimoya's own functions where there is one, and
[tangermeme](https://github.com/jmschrei/tangermeme) for the rest. If a `tangermeme`
or `ledidi` skill is installed, read it before calling those libraries.

| To | Call |
|---|---|
| score each base (DeepLIFT/SHAP) | `cherimoya.deep_lift_shap.deep_lift_shap` |
| score each base for every profile position | `cherimoya.pisa.pisa` |
| score every single-base change | `cherimoya.saturation_mutagenesis.saturation_mutagenesis` |
| score variants from a VCF by their log-counts | `cherimoya.variant_effect.variant_effect` |
| insert, remove or space motifs; score effects on the profile | tangermeme, with a wrapper |
| design sequences | ledidi, with a wrapper |

## Cherimoya's functions

They take the model itself, without a wrapper, and give a model trained with controls
zeros for them.

```python
from cherimoya import Cherimoya
from cherimoya.deep_lift_shap import deep_lift_shap
from cherimoya.pisa import pisa
from cherimoya.saturation_mutagenesis import saturation_mutagenesis
from cherimoya.variant_effect import variant_effect

model = Cherimoya.load("my_run.torch", device="cuda", compile=False)

X_attr = deep_lift_shap(model, X, output="logcounts", random_state=0)
X_ism = saturation_mutagenesis(model, X, output="logcounts")
X_pisa = pisa(model, X, channel=0, random_state=0)
effects, variants = variant_effect(model, "variants.vcf", "genome.fa")
```

- `X` is one-hot, `(n, 4, length)`. An N raises an error in `deep_lift_shap` and
  `pisa`.
- `output` is `"logcounts"`, `"profile"` for its shape, or `"negative_entropy"` for how
  peaked it is. Start with `"logcounts"`.
- `group` picks a signal group, 0 by default. `channel` in `pisa` picks a profile
  channel, such as 0 for the `+` strand and 1 for the `-` strand.
- By default, attributions are zero except at the bases in the sequence. Pass
  `hypothetical=True` for all four bases, which TF-MoDISco needs.
- `saturation_mutagenesis` returns scores too: the change in the prediction, less the
  mean over the four bases. Pass `raw_outputs=True` for the predictions.
- Set `random_state` to repeat the shuffled references of `deep_lift_shap` and `pisa`.
- `pisa` returns `(n, out_length, 4, length)`, about 34 MB per sequence of 2,114 bp.
  Run it on a few sequences.
- `variant_effect` returns the alternate allele's log-count less the reference's, and
  a table with one row per effect. It drops alleles that it cannot score, with a
  warning, so join on `variants` and not on the input. An insertion or deletion keeps
  both flanks, so its effect differs from one computed on the sequences of
  tangermeme's `extract_variants`, which keep their length.

## Fast paths

Each function takes a faster path where it helps, checks it against the slower one,
and falls back with a warning. `fast=False` turns it off.

| Function | The fast path is |
|---|---|
| `deep_lift_shap`, `pisa` | the same calculation, equal to rounding |
| `saturation_mutagenesis` | an approximation |
| `variant_effect` | an approximation, on a GPU for at least 12,288 variants; use `fast=False` when exact values matter |

`cherimoya attribute` uses the fast path of `deep_lift_shap`, and tangermeme's function
for saturation mutagenesis.

## Wrappers

Other tools need a model that returns one tensor. Wrap it, with `ControlWrapper`
inside, which does nothing for a model without controls:

```python
from cherimoya import ControlWrapper, LogCountWrapper

wrapper = LogCountWrapper(ControlWrapper(model), group=0)
```

| Wrapper | Returns |
|---|---|
| `LogCountWrapper` | log counts; the usual choice |
| `ProfileWrapper` | one number for the shape of the profile |
| `NegativeEntropyWrapper` | one number for how peaked the profile is |
| `ExpectedCountsWrapper` | expected reads at each base |
| `ControlWrapper` | the model's two outputs, with zeros for the controls |

On a model with several groups, always pass `group` to the first three. Without it,
`LogCountWrapper` returns a column per group and tangermeme attributes the first.

## Calling tangermeme directly

A tangermeme function that runs DeepLIFT needs Cherimoya's rule. Without it the
attributions may not add up to the change in the prediction:

```python
from tangermeme.deep_lift_shap import deep_lift_shap
from cherimoya.deep_lift_shap import attribution_ops

X_attr = deep_lift_shap(wrapper, X, additional_nonlinear_ops=attribution_ops(),
    random_state=0)
```

- Load the model with `compile=False`.
- Do not add a rule for `_ProfileLogitScaling`, as code for bpnet-lite's wrapper does:
  it replaces correct rules with a wrong one (issue #83).
- Use Cherimoya's wrappers, not those of bpnet-lite.
