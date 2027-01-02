# Input files

What each file is, which slot of the pipeline it fills, and what to confirm.

## Slots

| Slot | `pipeline-json` flag | JSON key | If missing |
|---|---|---|---|
| Genome | `-s` | `sequences` | ask the user |
| Signal | `-i`, repeatable | `signals` | ask the user |
| Control | `-c`, repeatable | `controls` | trains without one |
| Peaks | `-p`, repeatable | `loci` | MACS3 calls them, from local files of reads only |
| Negatives | `-neg`, repeatable | `negatives` | GC-matched regions are sampled |
| Motif database | `-m` | `motifs` | no seqlet annotation or marginalization |
| Exclusion list | none, JSON only | `exclusion_lists` | no region is excluded |

## File types

**Genome: `.fa`, `.fasta`.** It must be the build the reads were aligned to, with
the same chromosome names (`chr8` or `8`) as the peaks. A compressed FASTA must be
compressed with `bgzip`; plain gzip raises `UnsupportedCompressionFormat`.

**Signal and control.** Do not mix reads with bigWig or figwig files in one key.

| Files | What happens |
|---|---|
| reads: `.bam`, `.sam`, or fragments: `.bed`, `.tsv`, plain or `.gz` | `figwig bam2bw` converts them to bigWigs. Several `-i` are replicates, merged into one experiment. |
| bigWig: `.bw`, `.bigwig` | Used as they are. Several are separate outputs of the model, not replicates: merge replicates first. `loci` is required. |
| figwig: `.fw` | Used as it is; see below. `loci` is required. |

- Convert separate experiments of reads to bigWigs with `figwig bam2bw`, then give
  those. `cherimoya pipeline` refuses several groups of reads.
- Reads or fragments, `-f` and `-pe`: `references/assay-defaults.md`.
- For ChIP-seq the control is the input or IgG. A model trained with controls has
  to be evaluated with the same ones.

**Peaks: `.narrowPeak`, `.bed`, `.broadPeak`.** Windows are centered on the middle
of each peak. `fit_parameters.summits: true` centers them on the summit, which
needs a tenth column, so only a narrowPeak.

**Negatives: `.bed`.** Background regions. `fit_parameters.negative_ratio` sets how
many are drawn per peak in each epoch.

**Motif database: `.meme`.** TF-MoDISco finds motifs without one, but its report
does not name them.

## Grouping signals

The nesting of `signals` and `controls` sets what the model predicts:

| JSON | Meaning |
|---|---|
| `["a.bw", "b.bw"]` | two unstranded tracks, each with its own count |
| `[["plus.bw", "minus.bw"]]` | one stranded pair that shares a count |
| `["atac.bw", ["ctcf.+.bw", "ctcf.-.bw"]]` | an unstranded and a stranded experiment |

A stranded pair written flat raises no error. The model then treats the strands as
two experiments, and reverse-complement augmentation does not swap them. The
pipeline writes the right nesting for reads it converts. `pipeline-json` writes a
flat list, so for a stranded pair of bigWigs nest `signals` in the JSON by hand.

## Figwig files

A `.fw` file holds many tracks.

| JSON | Meaning |
|---|---|
| `["atlas.fw"]` | every track, each its own group; a `+` track followed by its `-` track is a pair |
| `[["ctcf.fw"]]` | every track in one group |
| `["atlas.fw#ctcf"]` | the track named `ctcf` |

Check the result with `cherimoya.io.normalize_signal_groups(signals)`, which
returns the tracks and the group sizes.

## Remote files

URLs (`http://`, `https://`, `s3://`, `gs://`) work for BAM files, if the peaks are
given. BED files of peaks, negatives and excluded regions can be `http://` or
`https://` URLs. The FASTA, fragment files, bigWigs and motif database have to be local.
The check before a run refuses URLs for those four, but does not look whether the other
URLs exist, so a wrong one fails at the step that opens it. Private buckets need
credentials in the environment: `AWS_*`, or `GCS_OAUTH_TOKEN` for `gs://`.
