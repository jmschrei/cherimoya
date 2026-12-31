Cherimoya
=========

.. image:: https://img.shields.io/pypi/v/cherimoya.svg
   :target: https://pypi.org/project/cherimoya/
   :alt: PyPI Version

.. image:: https://img.shields.io/badge/python-3.10+-blue.svg
   :alt: Python 3.10+

.. image:: https://img.shields.io/badge/license-MIT-green.svg
   :target: https://github.com/jmschrei/cherimoya/blob/main/LICENSE
   :alt: License


.. image:: ../imgs/cherimoya.png
   :width: 1000px
   :align: center
   :alt: Cherimoya logo

|

**A compact deep learning model for predicting genomic profile data from DNA
sequence.**

Cherimoya predicts the signal of genomics experiments, such as transcription
factor binding, chromatin accessibility and transcription initiation, from
DNA sequence. A trained model shows which bases and motifs drive the signal,
and predicts what a mutation would do to it. The model is a small
convolutional network with custom Triton GPU kernels for training and
inference, and one command runs every step from aligned reads through peak
calling, training and attribution to motifs.

.. admonition:: Under Active Development

   Cherimoya is still evolving and may introduce breaking changes between
   versions. Pin the version you train with if you need to reload
   checkpoints later.


Where to start
--------------

* **To run it on your data**, read :doc:`installation` and
  :doc:`quickstart`, then the recipe for your assay:
  :doc:`TF ChIP-seq <recipes/chipseq_tf>`, :doc:`ATAC-seq <recipes/atacseq>`,
  :doc:`DNase-seq <recipes/dnaseq>`, or a
  :doc:`comparison of conditions <recipes/differential>`.
  :doc:`tutorials/cli_pipeline` explains each step and file.
* **To use a trained model from Python**, read :doc:`tutorials/python_api`,
  then :doc:`tutorials/attribution` and :doc:`tutorials/variant_effect`.
* **To change the model or its training**, read :doc:`architecture` and
  :doc:`adapting`. :doc:`development` covers the repository and its tests.

:doc:`glossary` defines the terms used here, and :doc:`troubleshooting` lists
what can go wrong.


Ways to get it
--------------

* **The package**: ``pip install cherimoya``; see :doc:`installation`.
* **A Docker image**: ``docker pull ghcr.io/jmschrei/cherimoya:latest``. It is
  published on every push to ``main``.
* **Pretrained models**: the `Cherimoya Accessibility aTlas (CATv1)
  <https://huggingface.co/programmable-genomics/CATv1>`_ is a collection of
  about 7,500 Cherimoya models trained on about 1,500 DNase- and ATAC-seq
  experiments from ENCODE. :doc:`tutorials/save_load` shows how to load a
  model.
* **A Claude Code skill**: ``cherimoya install-skill`` teaches `Claude Code
  <https://claude.com/claude-code>`_ to choose settings for your assay, run
  the pipeline and explain the results; see
  :ref:`its options <cli-install-skill>`.


Design highlights
-----------------

* **Cheri Blocks** combine a dilated depthwise convolution, a normalization
  over the whole example and a channel-mixing MLP. The default model has nine
  of them, about 610K parameters and a receptive field of 1117 bp.
* **Several implementations, one set of weights.** Triton kernels train the
  model and run it on a GPU, and PyTorch operations run it anywhere else.
  :doc:`architecture` gives how closely they agree and :doc:`benchmarks` how
  fast they are.
* **Three optimizers.** Muon trains the projections inside the blocks, SGD the
  loss weights, and AdamW everything else.
* **One GPU or several.** Setting ``devices`` splits each batch across GPUs, so
  that every step sees the examples that one GPU would.
* **Learned loss balancing.** Each signal group has a learned weight for its
  profile loss and one for its count loss.
* **EMA weights.** Validation and the saved models use an exponential moving
  average of the parameters.


Citation
--------

If you use Cherimoya in published work, please cite `the repository
<https://github.com/jmschrei/cherimoya>`_. A formal preprint is forthcoming.


.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation
   quickstart
   tutorials/cli_pipeline
   glossary

.. toctree::
   :maxdepth: 2
   :caption: Recipes

   recipes/chipseq_tf
   recipes/atacseq
   recipes/dnaseq
   recipes/differential
   multi_task

.. toctree::
   :maxdepth: 2
   :caption: Using a Model

   tutorials/python_api
   tutorials/attribution
   tutorials/variant_effect
   tutorials/save_load

.. toctree::
   :maxdepth: 2
   :caption: Reference

   cli
   troubleshooting
   api/model
   api/training
   api/cheri
   api/wrappers
   api/deep_lift_shap
   api/pisa
   api/saturation_mutagenesis
   api/variant_effect
   api/io
   api/losses
   api/performance

.. toctree::
   :maxdepth: 2
   :caption: Background

   architecture
   adapting
   benchmarks

.. toctree::
   :maxdepth: 2
   :caption: Project

   development
   CHANGELOG
