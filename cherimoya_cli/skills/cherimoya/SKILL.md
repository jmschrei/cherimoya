---
name: cherimoya
description: >-
  Train, evaluate and use Cherimoya sequence-to-function models of genomic data
  (ATAC-seq, DNase-seq, ChIP-seq, CUT&RUN, PRO-seq) with the `cherimoya` command
  line or Python API. Use whenever asked to train a model on BAM, fragment, bigWig
  or figwig files; to write or fix a pipeline or fit JSON; to run or resume
  `cherimoya pipeline`, `fit`, `evaluate`, `attribute`, `seqlets`, `marginalize`,
  `negatives` or `detect-shift`; to load a `.torch` checkpoint; to compute
  attributions, PISA, saturation mutagenesis or variant effects with a Cherimoya
  model; to read performance.tsv, seqlets or TF-MoDISco output; or when a run
  fails, runs out of memory or has a count Pearson near zero. Router skill: read
  the task's file under `references/` first.
---

# Cherimoya

Cherimoya predicts the signal of a genomics assay from DNA sequence. The user
may be new to sequence models: use plain language and define a term when you
first use it.

## Rules for every task

1. **Ask about what a file cannot tell you.** A wrong answer to any of these
   trains without an error and gives a wrong model:
   - the assay, which decides strandedness and read shifts
   - the genome build, which the reads, peaks, FASTA and chromosome split share
   - whether the reads were already shifted (`cherimoya detect-shift` measures it)
2. **Never invent a path.** Training needs a genome FASTA and a signal file. Ask
   for a missing one. For a missing optional input, say what happens instead:
   MACS3 calls the peaks, GC-matched negatives are sampled, and without a motif
   database seqlet annotation and marginalization are skipped.
3. **Say which defaults you used and why**, in one sentence each. Quote values
   from `references/cli.md` or `cherimoya_cli/defaults.py`, not from memory.
4. **Ask before using GPUs on a shared machine**: how many, and which.

## Train a model

```bash
cherimoya pipeline-json -s genome.fa -i signal.bam -m motifs.meme \
    -n my_run -o my_run.pipeline.json
cherimoya pipeline -p my_run.pipeline.json
```

The first command needs flags for the assay. Read, in order:
`references/input-files.md`, `references/assay-defaults.md`,
`references/cli-training-pipeline.md`.

## Tasks

| To | Read |
|---|---|
| recognize the user's files, group stranded or multi-task signals, use figwig or remote files | `references/input-files.md` |
| choose strandedness, shifts, `-f` or `-pe`; measure a shift | `references/assay-defaults.md` |
| write or edit a pipeline JSON, run it, rerun one step | `references/cli-training-pipeline.md` |
| use another genome, several GPUs, SLURM or less memory; resume or repeat a run | `references/cli-training-pipeline.md` |
| find a subcommand, flag or default | `references/cli.md` |
| judge a model or explain an output file | `references/interpreting-outputs.md` |
| load a checkpoint, predict or train in Python | `references/using-in-python.md` |
| compute attributions, PISA, saturation mutagenesis or variant effects; design sequences | `references/using-tangermeme.md` |
| explain a term | `references/concepts.md` |

## Symptoms

Each is a heading of `references/troubleshooting.md`, unless another file is named.

| If | Section |
|---|---|
| `Pipeline cannot start; the following inputs are missing` | *The pipeline stops before the first step* |
| `No locus of ... is on the chromosomes of ...` | *The pipeline stops before the first step* |
| `Could not open alignment file` for a URL | *A remote BAM cannot be opened* |
| `Must provide value for '...'` or `is not a setting and has no effect` | *A JSON key is rejected or ignored* |
| `CUDA out of memory` | *CUDA out of memory* |
| `Training diverged` | *Training diverged* |
| count Pearson near zero | *Count Pearson is near zero* |
| `The resume file was written by a run with different settings` | *A resumed run is refused* |
| `Convergence deltas too high` | *Convergence deltas too high* |
| `torch._dynamo` or `CUDAGraphs` in a traceback | *torch.compile or CUDA graph error* |
| `KeyError: 'config'` or `Weights only load failed` | *Cherimoya.load rejects a checkpoint* |
| the loaded model scores differently than the training log | `references/interpreting-outputs.md`, *Checkpoints* |

For anything not covered here, use <https://cherimoya.readthedocs.io>.
