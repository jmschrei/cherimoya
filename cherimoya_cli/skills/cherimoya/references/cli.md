# Subcommands, flags and defaults

Every flag and key: <https://cherimoya.readthedocs.io/en/latest/cli.html>.

| To | Subcommand | Takes |
|---|---|---|
| write a pipeline JSON | `pipeline-json` | flags |
| run every step | `pipeline` | JSON |
| train and evaluate | `fit` | JSON |
| score a model on held-out chromosomes | `evaluate` | JSON |
| compute attributions | `attribute` | JSON |
| call seqlets in attributions | `seqlets` | JSON |
| measure the response to inserted motifs | `marginalize` | JSON |
| sample GC-matched negatives | `negatives` | flags |
| measure the shift that reads carry | `detect-shift` | flags |
| install this skill | `install-skill` | flags |

A JSON is passed with `-p`. In `pipeline-json`, `-p` is the peaks. `-i` is the signal
in `pipeline-json`, the peaks in `negatives` and the reads in `detect-shift`.

## Flags

`pipeline-json`: `-s` genome, `-i` signal, `-n` name and `-o` output JSON are
required. `-c` control, `-p` peaks, `-neg` negatives and `-m` motifs are optional.
`-i`, `-c`, `-p` and `-neg` can be repeated. `-u`, `-f`, `-pe`, `-ps`, `-ns` and
`-sf` are in `references/assay-defaults.md`.

`negatives`: `-i` peaks, `-f` genome and `-o` output BED are required. With `-b`
bigWig, regions with more signal than `-a` (0.5) times the 1st percentile of the peaks are
dropped.
`-l` GC bin width (0.02), `-n` largest fraction of N (0.1), `-w` input window
(2114), `-x` signal window (1000), `--random_state` (0), `-v` verbose.

`detect-shift`: `-i` a sorted BAM or a fragment file and `-s` genome are required.
`-a` `atac` or `dnase` (`atac`), `-c` chromosome (the first with enough reads), `-r`
most reads (2000000), `-w` window (20). It prints JSON. The exit code is 0 with a
verdict, 1 if inconclusive and 2 if it cannot measure.

`install-skill`: `-d` skills directory (`~/.claude/skills`), `--symlink`, and `-f`,
which deletes the installed copy first.

## Defaults

| Key | Default | Meaning |
|---|---|---|
| `in_window`, `out_window` | 2114, 1000 | input and output length, bp |
| `device`, `dtype` | `"cuda"`, `"float32"` | |
| `compile_mode` | `"max-autotune"` | see `references/using-in-python.md`, *Compiling* |
| `random_state` | 0 | |
| `fit_parameters.n_filters`, `.n_layers`, `.expansion` | 128, 9, 2 | model size |
| `fit_parameters.batch_size` | 64 | total over the GPUs |
| `fit_parameters.max_epochs` | 20 | |
| `fit_parameters.min_total_steps` | 20000 | raises `max_epochs` until the run has this many steps |
| `fit_parameters.early_stopping` | `null` | off; a number is the epochs without improvement to wait |
| `fit_parameters.negative_ratio` | 0.25 | negatives per peak per epoch |
| `fit_parameters.max_jitter` | 500 | largest random shift of a peak, bp |
| `fit_parameters.reverse_complement` | `true` | augmentation |
| `fit_parameters.num_workers`, `.num_threads` | 1, 4 | per GPU; raise `num_threads` to train on a CPU |
| `fit_parameters.validation_chroms` | chr8, chr20 | choose the checkpoint |
| `fit_parameters.test_chroms` | chr1, chr3, chr6 | scored once, after training |
| `attribute_parameters.algorithm` | `"deep_lift_shap"` | or `"saturation_mutagenesis"` |
| `attribute_parameters.output` | `"logcounts"` | or `"profile"`, `"negative_entropy"` |
| `attribute_parameters.attr_window` | 400 | central bp that are kept; `null` in the generated JSON |
| `attribute_parameters.batch_size` | 64 | |
| `seqlet_parameters.threshold` | 0.01 | p-value |
| `marginalize_parameters.n_loci` | 100 | background sequences per motif |

For a quick test, set `max_epochs` to 1 and `min_total_steps` to `null`. Otherwise
the run is still extended to 20,000 steps.

`fit_parameters.loss_weights` is `null`, which learns the balance of the profile and
count losses. To fix it, use `[1.333, 0.274]`, which reproduces the balance that the
learned weights reach. The profile loss is divided by each group's read depth first,
so do not adjust the weights for depth.
