<img src="https://raw.githubusercontent.com/jmschrei/cherimoya/main/imgs/cherimoya.png">

[![PyPI Downloads](https://static.pepy.tech/personalized-badge/cherimoya?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/cherimoya)
[![PyPI Version](https://img.shields.io/pypi/v/cherimoya.svg)](https://pypi.org/project/cherimoya/)
![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/jmschrei/cherimoya/blob/main/LICENSE)
[![Documentation](https://img.shields.io/badge/docs-readthedocs-blue.svg)](https://cherimoya.readthedocs.io)

[[CATv1]](https://huggingface.co/programmable-genomics/CATv1)

> [!IMPORTANT]
> Cherimoya is under active development and may introduce breaking changes between versions. Pin the version you train with if you need to reload checkpoints later.

Cherimoya is a compact deep learning model that predicts the results of genomics experiments from DNA sequence. You give it a reference genome and the aligned reads (or coverage tracks) of an experiment such as ATAC-seq, DNase-seq, ChIP-seq or PRO-seq. It learns to predict, for any 2,114 bp sequence, how many reads fall in the central 1,000 bp and where they fall. The trained model can then show which bases and motifs drive the signal, and predict what a mutation would do to it. The model builds on ChromBPNet, and one command runs every step from aligned reads to motifs.

> [!NOTE]
> Check out the [Cherimoya Accessibility aTlas (CATv1)](https://huggingface.co/programmable-genomics/CATv1), a collection of ~7,500 Cherimoya models trained on ~1,500 DNase- and ATAC-seq experiments from ENCODE!

### Installation

```bash
pip install cherimoya          # or: uv pip install cherimoya
```

From source:

```bash
git clone https://github.com/jmschrei/cherimoya.git
cd cherimoya && pip install -e .
```

A Docker image is published on every push to `main`: `docker pull ghcr.io/jmschrei/cherimoya:latest`.

Training needs an NVIDIA GPU, and the default settings fit on one with 16 GB of memory. Without a GPU, a trained model still runs, but training is impractically slow. See the [installation guide](https://cherimoya.readthedocs.io/en/latest/installation.html) and its [hardware section](https://cherimoya.readthedocs.io/en/latest/installation.html#hardware-expectations).

### Quickstart

You need a genome FASTA file, the aligned reads of one experiment, and optionally a motif database in MEME format such as JASPAR. For paired-end ATAC-seq reads that have not been shifted:

```bash
cherimoya pipeline-json -s hg38.fa -i atac.bam -m JASPAR_2024.meme \
    -n my_atac -o my_atac.json -u -pe -ps 4 -ns -4

cherimoya pipeline -p my_atac.json
```

The first command writes every setting to a JSON file that you can edit. The second calls peaks, samples background regions, trains and evaluates the model, computes attributions, and finds motifs. The default chromosome split is for human (hg38); [other genomes](https://cherimoya.readthedocs.io/en/latest/tutorials/cli_pipeline.html#running-on-a-non-hg38-reference) need their own.

<img src="https://raw.githubusercontent.com/jmschrei/cherimoya/main/imgs/pipeline.png" width=70%>

| Output | What it is |
|---|---|
| `my_atac.torch` | the trained model |
| `my_atac.test.performance.tsv` | its accuracy on chromosomes it never saw |
| `my_atac_modisco/` | an HTML report of the motifs it learned |
| `my_atac_marginalize/` | an HTML report of its response to each known motif |

To judge a model, start with `count_pearson` in the performance file, the correlation between predicted and measured signal across peaks. As a rough guide, [0.5 is usable and 0.7 is strong](https://cherimoya.readthedocs.io/en/latest/tutorials/python_api.html#interpreting-the-metrics). The [pipeline walkthrough](https://cherimoya.readthedocs.io/en/latest/tutorials/cli_pipeline.html) lists every output, and there are recipes for [TF ChIP-seq](https://cherimoya.readthedocs.io/en/latest/recipes/chipseq_tf.html), [ATAC-seq](https://cherimoya.readthedocs.io/en/latest/recipes/atacseq.html) and [DNase-seq](https://cherimoya.readthedocs.io/en/latest/recipes/dnaseq.html), which differ in strandedness, read shifts and controls.

### Python

```python
import torch
from cherimoya import Cherimoya
from cherimoya.deep_lift_shap import deep_lift_shap

model = Cherimoya.load("my_atac.torch", device="cuda", compile=False).eval()

# X: one-hot encoded DNA, shape (n, 4, 2114), in any dtype
with torch.no_grad():
    y_profile, y_counts = model(X.float().cuda())   # (n, 1, 1000) logits, (n, 1) log counts

X_attr = deep_lift_shap(model, X, random_state=0)   # (n, 4, 2114)
```

`tangermeme.io.extract_loci` makes `X` from a FASTA and a BED file. The [Python tutorial](https://cherimoya.readthedocs.io/en/latest/tutorials/python_api.html) covers training, and [saving and loading](https://cherimoya.readthedocs.io/en/latest/tutorials/save_load.html) covers checkpoints.

### What you can do

- Train on any stranded or unstranded coverage track, or on [several assays at once](https://cherimoya.readthedocs.io/en/latest/multi_task.html), on one GPU or [several](https://cherimoya.readthedocs.io/en/latest/cli.html#training-on-several-devices).
- [Attribute](https://cherimoya.readthedocs.io/en/latest/tutorials/attribution.html) the predicted counts or profile to each base, with DeepLIFT/SHAP or saturation mutagenesis.
- Attribute [every position of the profile](https://cherimoya.readthedocs.io/en/latest/tutorials/attribution.html#pisa-attributions-of-every-profile-position) with PISA.
- Discover motifs with [TF-MoDISco](https://cherimoya.readthedocs.io/en/latest/tutorials/attribution.html#tf-modisco-motif-discovery) and [name them](https://cherimoya.readthedocs.io/en/latest/tutorials/attribution.html#tomtom-lite-annotation) with tomtom-lite.
- [Score the variants of a VCF](https://cherimoya.readthedocs.io/en/latest/tutorials/variant_effect.html#scoring-the-variants-of-a-vcf-python), insertions and deletions included.
- [Insert motifs](https://cherimoya.readthedocs.io/en/latest/tutorials/variant_effect.html#motif-marginalization-cli) into background sequences and measure the response.
- [Compare conditions](https://cherimoya.readthedocs.io/en/latest/recipes/differential.html) with one model for each.

### The model

<img src="https://raw.githubusercontent.com/jmschrei/cherimoya/main/imgs/cheri-model.png">

The default model has about 610K parameters. Its nine **Cheri Blocks** each combine a dilated depthwise convolution, a normalization over the whole example, and a small MLP, and give it a receptive field of 1,117 bp. One head predicts the profile and the other the log counts.

<img src="https://raw.githubusercontent.com/jmschrei/cherimoya/main/imgs/cheri-block.png">

Custom Triton kernels run the blocks on a GPU: the default model predicts a batch of 64 sequences in [1.37 ms in float32 on an H200](https://cherimoya.readthedocs.io/en/latest/benchmarks.html#whole-model-prediction). The [architecture page](https://cherimoya.readthedocs.io/en/latest/architecture.html) explains the design, which came out of agent-driven automated search, the loss and the three-optimizer training recipe. To change the training, start from the arguments of [`cherimoya.training.fit` and its `CherimoyaModule`](https://cherimoya.readthedocs.io/en/latest/api/training.html).

### Claude Code skill

Cherimoya ships a skill that teaches [Claude Code](https://claude.com/claude-code) to choose settings for your assay, run the pipeline and explain the results. Install it, restart Claude Code, and describe what you want, such as *"train a Cherimoya model on this ChIP-seq BAM"*:

```bash
cherimoya install-skill          # after an upgrade, add --force to replace the old copy
```

It is copied to `~/.claude/skills/cherimoya`; see [the other options](https://cherimoya.readthedocs.io/en/latest/cli.html#cherimoya-install-skill).

### Documentation

Everything is at [cherimoya.readthedocs.io](https://cherimoya.readthedocs.io).

- **New to the field:** the [glossary](https://cherimoya.readthedocs.io/en/latest/glossary.html), and [troubleshooting](https://cherimoya.readthedocs.io/en/latest/troubleshooting.html) when something goes wrong.
- **Running it on your data:** the [pipeline walkthrough](https://cherimoya.readthedocs.io/en/latest/tutorials/cli_pipeline.html) and the [CLI reference](https://cherimoya.readthedocs.io/en/latest/cli.html).
- **Building on it:** the [public API, code layout and tests](https://cherimoya.readthedocs.io/en/latest/development.html), and the [changelog](https://cherimoya.readthedocs.io/en/latest/CHANGELOG.html).

### Citation

If you use Cherimoya in published work, please cite the repository. A formal preprint is forthcoming.

### License

MIT. See [`LICENSE`](https://github.com/jmschrei/cherimoya/blob/main/LICENSE).
