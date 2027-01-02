# The training pipeline

Confirm the inputs (`references/input-files.md`) and assay
(`references/assay-defaults.md`) first.

## 1. Write the JSON

```bash
cherimoya pipeline-json \
    -s genome.fa \
    -i chip_rep1.bam -i chip_rep2.bam \
    -c input.bam \
    -p peaks.narrowPeak \
    -m motifs.meme \
    -n my_run \
    -o my_run.pipeline.json
```

`-n` is the prefix of every output file, and can include a folder. `-c`, `-p`,
`-neg` and `-m` are optional.

## 2. Edit it

- `name`, `sequences`, `loci`, `negatives` and `signals` have to be present.
  `null` for `loci` or `negatives` makes the pipeline produce them.
- A section such as `fit_parameters` can hold only the keys you change.
- `"dry_run": true` checks the inputs and chromosomes and writes the JSON of each
  step without running any. Show the user those before a long run. It does not
  look for the GPU or the programs that the steps call.

### Another genome

The default chromosome lists are for hg38. Set all of these, here for mouse:

```json
{
	"preprocessing_parameters": {"callpeaks_gsize": "mm"},
	"fit_parameters": {
		"training_chroms": ["chr1", "chr3", "chr4", "chr5", "chr6", "chr7",
			"chr10", "chr11", "chr12", "chr13", "chr14", "chr15", "chr16", "chr17",
			"chr18", "chr19", "chrX"],
		"validation_chroms": ["chr8"],
		"test_chroms": ["chr2", "chr9"]
	},
	"attribute_parameters": {"chroms": null},
	"marginalize_parameters": {"chroms": null}
}
```

- `null` for `chroms` means every chromosome. The seqlet step uses the attribution
  step's.
- `test_chroms: null` skips the test evaluation.
- A mouse run with the hg38 lists raises no error, because the names overlap.
- `marginalize_parameters.chroms` is not in the generated JSON and is not checked
  before the run. Without it the last step uses the hg38 list.

### Several GPUs

Set `fit_parameters.devices` to their number, or `-1` for all visible ones.

- `batch_size` is the total over the GPUs, and `devices` has to divide it. The
  steps and the schedule stay the same.
- The first visible GPUs are used: choose with
  `CUDA_VISIBLE_DEVICES=2,3 cherimoya pipeline -p my_run.pipeline.json`.
- Each GPU's process loads the whole training set, so host memory grows.
- Start it from a terminal or a batch script, not from a notebook.
- Under SLURM, run `srun cherimoya fit -p my_run.fit.json`, not `pipeline`, on one
  node with `--ntasks-per-node` equal to `devices`. A dry run of the pipeline writes
  that JSON. The bigWigs and BED files it names have to exist, so start from bigWigs,
  peaks and negatives.

### Less memory

- GPU: lower `fit_parameters.batch_size`, or set `fit_parameters.dtype` to
  `"bfloat16"`.
- Host, with many bigWigs of read counts: set `fit_parameters.signal_dtype` to
  `"uint16"`, which is exact up to 65,535. An integer dtype rounds normalized
  signal, with a warning. Figwig files are held in a narrow dtype already.

### Resume a run

Set `fit_parameters.resume` to `true` before the first run. `fit` then writes
`{name}.resume.ckpt` after every epoch and removes it at the end. If the run dies,
run `cherimoya fit -p my_run.fit.json` again. A run started without it cannot be
continued. The model, data, batch size, epochs, precision, learning rates, weight
decays and loss weights have to stay the same. Delete the file to start over.

If the pipeline died after training, set `model` to `{name}.torch`, `signals` and
`controls` to the bigWigs it made, and `loci` and `negatives` to its BED files. It
then goes on from attribution.

### Repeat a run, or train replicates

`random_state` is 0, so the same JSON sees the same examples in the same order from
the same initial weights. Give each replicate its own seed. Runs are identical on
the CPU. On a GPU they drift apart, unless top-level `compile_mode` is `"default"`,
and even then nothing guarantees it.

### Progress and skipping

- With `verbose: true`, the pipeline's default, `fit` prints one row per epoch, and
  a progress bar in a terminal. Set `fit_parameters.progress_bar` to `false` when
  several runs share one.
- `"skip": true` skips a step in `fit_parameters`, `attribute_parameters`,
  `seqlet_parameters`, `annotation_parameters` or `marginalize_parameters`. Later
  steps then need its files from an earlier run. TF-MoDISco has no `skip`.

## 3. Run it

```bash
cherimoya pipeline -p my_run.pipeline.json
```

Missing files, a missing GPU or program, and peaks that are not on the chromosomes
of the training or attribution step stop it before any long step. Peaks that MACS3
calls are checked once it has run. Relay every warning to the user.

| Step | Runs if | Writes |
|---|---|---|
| 0.1 MACS3 | `loci` is `null` | `{name}_peaks.narrowPeak` |
| 0.2 `figwig bam2bw` | signals or controls are reads | `{name}.bw`, or `{name}.+.bw` and `{name}.-.bw`; the same after `{name}.control` |
| 0.3 negatives | `negatives` is `null` | `{name}.negatives.bed` |
| 1 fit and evaluate | `model` is `null` | `{name}.torch`, logs, `{name}.{validation,test}.performance.tsv` |
| 2 attribute | always | `{name}.attributions.*` |
| 3.1 seqlets | always | `{name}.seqlets.bed` |
| 3.2 annotation | `motifs` is set | `{name}.seqlets_annotated.bed`, `{name}.motif_seqlet_count.tsv` |
| 4 TF-MoDISco | always | `{name}_modisco_results.h5`, `{name}_modisco/` |
| 5 marginalize | `motifs` is set | `{name}_marginalize/` |

What each file holds: `references/interpreting-outputs.md`.

## 4. Rerun one step

```bash
cherimoya fit -p my_run.fit.json
cherimoya evaluate -p my_run.test.evaluate.json
cherimoya attribute -p my_run.attribute.json
cherimoya seqlets -p my_run.seqlets.json
cherimoya marginalize -p my_run.marginalize.json
```

These files hold every setting of the step, and `signals` in the fit JSON names the
bigWigs. The other steps write no JSON.
