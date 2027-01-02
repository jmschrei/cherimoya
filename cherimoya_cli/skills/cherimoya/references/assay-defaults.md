# Settings by assay

The defaults are stranded, unshifted, single-end reads. That is right for TF
ChIP-seq and wrong for ATAC-seq and DNase-seq. Confirm the assay and these settings
with the user, since a wrong one raises no error.

## Flags

| Input | Flags of `cherimoya pipeline-json` |
|---|---|
| ATAC-seq, paired-end BAM, not shifted | `-u -ps 4 -ns -4 -pe` |
| ATAC-seq, fragment file, not shifted | `-u -ps 4 -ns -4 -f` |
| DNase-seq, single-end BAM, not shifted | `-u -ps 0 -ns 1` |
| DNase-seq, paired-end BAM, not shifted | `-u -ps 0 -ns 1 -pe` |
| TF ChIP-seq, single-end BAM | `-c input.bam` |
| TF ChIP-seq, paired-end BAM | `-c input.bam -pe` |
| Stranded bigWigs, such as of PRO-seq | none; do not pass `-u`, and nest the pair in the JSON: `references/input-files.md`, *Grouping signals* |

- The ATAC-seq and DNase-seq offsets are ChromBPNet's.
- TF ChIP-seq is modeled as two strands, so do not pass `-u`. Histone ChIP-seq is
  sometimes modeled unstranded: ask.
- For PRO-seq reads, make the bigWigs first. The pipeline counts the 5' end of each
  read on the strand the read maps to, and has no setting for the other end or strand;
  `figwig bam2bw` does (`-3p`, `--opposite_strand`).
- There is no recipe for CUT&RUN. Ask whether to model the strands apart (no `-u`) or
  together (`-u`), and whether the reads need a shift.
- For an unknown coverage track, ask. If nobody knows, use `-u` and no shift.

## Reads or fragments

| File | Flag |
|---|---|
| fragments, usually `.tsv.gz` or `.bed.gz`, such as from Cell Ranger | `-f` |
| BAM of paired-end reads | `-pe` |
| BAM of single-end reads | neither |

`-f` makes MACS3 and `figwig bam2bw` read both ends of each fragment. `-pe` only
sets the MACS3 format to `BAMPE`, and does nothing with `-f`. If the flag and the
file disagree, stop and ask.

## Is the input already shifted?

Many ATAC-seq fragment files are, and shifting twice is wrong. Measure it:

```bash
cherimoya detect-shift -i atac.bam -s genome.fa            # ATAC-seq
cherimoya detect-shift -i dnase.bam -s genome.fa -a dnase  # DNase-seq
```

| `verdict` | ATAC-seq | DNase-seq |
|---|---|---|
| `none` | `-ps 4 -ns -4` | `-ps 0 -ns 1` |
| `+4/-4` | no shift | |
| `+4/-5` | `-ps 0 -ns 1` | |
| `0/+1` | | no shift |
| `inconclusive` | ask the user | ask the user |

Keep the other flags in every case.

## Other preprocessing settings

These are keys of `preprocessing_parameters` in the pipeline JSON.

| Key | Default | Change it when |
|---|---|---|
| `callpeaks_gsize` | `"hs"` | the genome is not human: `"mm"` for mouse, or the effective size |
| `callpeaks_q` | `0.05` | MACS3 calls too few peaks (0.1) or too many (0.01) |
| `scale_factor` | `1` | counts have to be scaled; also `-sf` |
| `n_jobs` | `8` | `figwig bam2bw` should use more or fewer cores |

Another genome also needs its own chromosome lists:
`references/cli-training-pipeline.md`, *Another genome*.

Worked examples: [ATAC-seq](https://cherimoya.readthedocs.io/en/latest/recipes/atacseq.html),
[DNase-seq](https://cherimoya.readthedocs.io/en/latest/recipes/dnaseq.html),
[TF ChIP-seq](https://cherimoya.readthedocs.io/en/latest/recipes/chipseq_tf.html).
