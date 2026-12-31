"""Tests of `cherimoya.variant_effect.variant_effect` on the CPU, where it
takes the exact path, against predictions for sequences built by hand."""

import types
import warnings

import numpy
import pandas
import pyfaidx
import pytest
import torch

from tangermeme.io import extract_variants

from cherimoya import _variant_effect_engine as engine
from cherimoya import variant_effect as module
from cherimoya.variant_effect import variant_effect

from . import deep_lift_shap_engine_helpers as tiny


WINDOW = 256
VARIANTS = [
	("chr2", 700, 1, "T"), ("chr1", 900, 1, "G"), ("chr1", 400, 1, "ACCGT"),
	("chr1", 400, 4, "A"), ("chr1", 620, 3, "GTC"), ("chr1", 403, 2, "GGTTA"),
	("chr1", 1000, 30, "C"), ("chr2", 129, 1, "A,C"), ("chr2", 1073, 1, "T"),
]


@pytest.fixture(scope="module")
def model():
	return tiny.tiny_model("A")


@pytest.fixture(scope="module")
def genome():
	rng = numpy.random.RandomState(0)
	return {name: "".join(rng.choice(list("ACGT"), length)) for name, length in
		(("chr1", 1500), ("chr2", 1200))}


@pytest.fixture(scope="module")
def fasta(genome, tmp_path_factory):
	path = tmp_path_factory.mktemp("variant_effect") / "genome.fa"
	path.write_text("".join(">{}\n{}\n".format(name, x) for name, x in
		genome.items()))
	return str(path)


@pytest.fixture(scope="module")
def variants(genome):
	return pandas.DataFrame([(chrom, pos, genome[chrom][pos-1:pos-1+n], alt)
		for chrom, pos, n, alt in VARIANTS],
		columns=["CHROM", "POS", "REF", "ALT"], index=range(10, 19))


def _one_hot(text):
	return torch.stack([torch.tensor([c == base for c in text]) for base in
		"ACGT"]).float()[None]


def _by_hand(model, genome, variants, group=0):
	"""One prediction per sequence, with the alleles spliced as strings."""

	X_ctl = lambda X: (torch.zeros(1, model.n_control_tracks, X.shape[-1])
		if model.n_control_tracks else None)
	effects = []
	with torch.no_grad():
		for row in variants.itertuples():
			text, start = genome[row.CHROM], row.POS - 1
			left = text[start - WINDOW//2:start]
			right = text[start:start + WINDOW//2]
			assert right.startswith(row.REF)
			X_ref = _one_hot(left + right)
			X_alt = _one_hot(left + row.ALT + right[len(row.REF):])
			y = [model(X, X_ctl(X))[1][0] for X in (X_ref, X_alt)]
			y = y[1] - y[0]
			effects.append(y.mean() if group is None else y[group])
	return torch.stack(effects)


def _ours(model, variants, sequences, **kwargs):
	with warnings.catch_warnings():
		warnings.simplefilter("error")
		return variant_effect(model, variants, sequences, **{
			"in_window": WINDOW, "device": "cpu", **kwargs})


@pytest.mark.parametrize("config, group", [("A", 0), ("B", 0), ("B", 1),
	("B", None)])
def test_effects_match_spliced_sequences(genome, fasta, variants, config,
	group):
	"""Config B has two groups and a control track."""

	model = tiny.tiny_model(config)
	effects, kept = _ours(model, variants, fasta, group=group)
	assert effects.shape == (10,) and effects.dtype == torch.float32
	theirs = _by_hand(model, genome, kept, group)
	assert theirs.abs().min() > 1e-4
	assert torch.allclose(effects, theirs, atol=2e-6)


def test_the_variants_are_those_of_extract_variants(model, fasta, variants):
	_, kept = _ours(model, variants, fasta)
	theirs = extract_variants(variants, fasta, in_window=WINDOW).variants
	pandas.testing.assert_frame_equal(kept, theirs)


def test_substitutions_match_extract_variants(model, fasta, variants):
	"""The two only define insertions and deletions differently."""

	effects, kept = _ours(model, variants, fasta)
	X_ref, X_alt, _ = extract_variants(variants, fasta, in_window=WINDOW)
	with torch.no_grad():
		theirs = (model(X_alt.float())[1] - model(X_ref.float())[1])[:, 0]
	same = torch.tensor((kept.REF.str.len() == kept.ALT.str.len()
		).tolist())
	assert same.any() and not same.all()
	assert torch.allclose(effects[same], theirs[same], atol=2e-6)
	assert not torch.allclose(effects[~same], theirs[~same], atol=1e-3)


@pytest.mark.parametrize("kind", ["fasta", "one-hot", "vcf"])
def test_the_kinds_of_input(model, genome, fasta, variants, kind, tmp_path):
	theirs = _ours(model, variants, fasta)[0]
	sequences = fasta
	if kind == "fasta":
		sequences = pyfaidx.Fasta(fasta)
	elif kind == "one-hot":
		sequences = {name: _one_hot(x)[0].to(torch.int8) for name, x in
			genome.items()}
	else:
		path = tmp_path / "variants.vcf"
		path.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL"
			"\tFILTER\tINFO\n" + "".join("{}\t{}\t.\t{}\t{}\t.\t.\t.\n".format(
			*row) for row in variants.itertuples(index=False)))
		variants = str(path)
	assert torch.equal(_ours(model, variants, sequences)[0], theirs)


def test_order_and_batch_size_do_not_matter(model, fasta, variants):
	effects, kept = _ours(model, variants, fasta)
	order = numpy.random.RandomState(1).permutation(len(kept))
	shuffled, kept_ = _ours(model, kept.iloc[order], fasta, batch_size=1)
	assert list(kept_.index) == list(kept.index[order])
	assert torch.allclose(shuffled, effects[torch.from_numpy(order)],
		atol=2e-6)


def test_a_variant_off_the_chromosome_is_dropped(model, genome, fasta):
	"""The first and last positions with a whole window are 129 and 1373."""

	variants = pandas.DataFrame([("chr1", pos, genome["chr1"][pos-1], alt)
		for pos in (128, 129, 1373, 1374) for alt in "ACGT"
		if alt != genome["chr1"][pos-1]],
		columns=["CHROM", "POS", "REF", "ALT"])
	with pytest.warns(RuntimeWarning, match="Dropped 6 of 12"):
		effects, kept = variant_effect(model, variants, fasta,
			in_window=WINDOW, device="cpu")
	assert set(kept.POS) == {129, 1373} and len(effects) == 6


def test_a_deletion_of_the_whole_output_is_dropped(model, genome, fasta):
	"""The output has 94 positions, and a REF of up to 100 fits the window."""

	assert 200 - 2 * model.trimming == 94
	text = genome["chr1"][599:]
	variants = pandas.DataFrame([("chr1", 600, text[:n], alt) for n, alt in
		((94, text[0]), (95, text[0] + "G"), (95, text[0]), (100, text[0]))],
		columns=["CHROM", "POS", "REF", "ALT"])
	with pytest.warns(RuntimeWarning, match="Dropped 2 of 4 .* output has, 94"):
		effects, kept = variant_effect(model, variants, fasta, in_window=200,
			device="cpu")
	assert list(kept.index) == [0, 1]
	assert torch.isfinite(effects).all()


def test_a_model_that_reuses_its_output(genome, fasta, variants):
	"""As a compiled model does, whose graphs own the memory they write to."""

	model, outputs = tiny.tiny_model("A"), {}
	forward = model._forward_fn

	def reuse(X, X_ctl=None):
		y = forward(X, X_ctl)
		kept = outputs.setdefault(X.shape, y)
		for a, b in zip(kept, y):
			a.copy_(b)
		return kept

	theirs = _ours(model, variants, fasta)[0]
	model._forward_fn = reuse
	assert torch.equal(_ours(model, variants, fasta)[0], theirs)


def test_no_variants(model, fasta, variants):
	effects, kept = _ours(model, variants.iloc[:0], fasta)
	assert effects.shape == (0,) and len(kept) == 0


def test_an_unknown_character_is_all_zeros(model, genome, tmp_path):
	text = genome["chr1"][:450] + "NNN" + genome["chr1"][453:]
	path = tmp_path / "unknown.fa"
	path.write_text(">chr1\n{}\n".format(text))
	variants = pandas.DataFrame({"CHROM": ["chr1"], "POS": [440],
		"REF": [text[439]], "ALT": ["ACG"]})
	effects, kept = _ours(model, variants, str(path))
	assert torch.allclose(effects, _by_hand(model, {"chr1": text}, kept),
		atol=2e-6)


def test_the_model_is_left_as_it_was(fasta, variants):
	model = tiny.tiny_model("A").train()
	before = {name: x.clone() for name, x in model.state_dict().items()}
	effects = _ours(model, variants, fasta)[0]
	assert model.training and not effects.requires_grad
	for name, x in model.state_dict().items():
		assert torch.equal(x, before[name])


def test_the_group_is_checked(model, fasta, variants):
	with pytest.raises((IndexError, ValueError)):
		variant_effect(model, variants, fasta, group=1, in_window=WINDOW,
			device="cpu")


def test_logcounts_in_pytorch_operations():
	for config in "AB":
		model, X = tiny.tiny_model(config), tiny.sequences(config).float()
		X_ctl = (torch.zeros(len(X), model.n_control_tracks, X.shape[-1])
			if model.n_control_tracks else None)
		with torch.no_grad():
			assert torch.allclose(engine.logcounts(model, X), model(X, X_ctl)[1],
				atol=1e-6)


def test_the_models_the_engine_takes(monkeypatch):
	"""Trimming is 53 and the reach 17 for three blocks."""

	monkeypatch.setattr(engine, "HAS_TRITON", True)
	cuda, model = torch.device("cuda"), tiny.tiny_model("A")
	assert engine.reach(model) == 17
	assert "GPU" in engine.supports(model, WINDOW, torch.device("cpu"))
	assert engine.supports(model, 2 * 116, cuda) is None
	assert "output" in engine.supports(model, 2 * 115, cuda)
	assert "in_window" in engine.supports(model, 2 * 66, cuda)
	assert "hidden" in engine.supports(tiny.tiny_model("B"), WINDOW, cuda)
	assert "float32" in engine.supports(tiny.tiny_model("A").double(), WINDOW,
		cuda)

	model.blocks[1].linear1.register_forward_hook(lambda *args: None)
	assert "hook" in engine.supports(model, WINDOW, cuda)


def test_the_cpu_does_not_try_the_fast_path(model, fasta, variants,
	monkeypatch):
	def fail(*args):
		raise AssertionError

	monkeypatch.setattr(module, "_fast", fail)
	_ours(model, variants, fasta)


@pytest.mark.parametrize("sizes", [[1], [7], [160], [3, 1, 1, 90, 2], [5] * 33])
@pytest.mark.parametrize("fits", [1, 4, 11, 1000])
def test_a_batch_that_does_not_fit_is_halved(monkeypatch, sizes, fits):
	"""Each variant is scored once, in order and with its own reference, and
	the error is raised when the smallest batch allowed does not fit."""

	firsts = 10 + numpy.cumsum([0] + sizes)
	batch = (64, numpy.arange(len(sizes)), firsts)
	expected = torch.tensor([(v, r) for r, size in enumerate(sizes)
		for v in range(firsts[r], firsts[r] + size)])
	tried = []

	def run(built, table, which, part):
		length, starts, firsts = part
		tried.append(int(firsts[-1] - firsts[0]))
		if tried[-1] > fits:
			raise torch.cuda.OutOfMemoryError("no memory")
		return (torch.arange(firsts[0], firsts[-1]), torch.from_numpy(
			numpy.repeat(starts, numpy.diff(firsts))))

	monkeypatch.setattr(module, "_run", run)
	built = types.SimpleNamespace(halvings=0)
	try:
		scored = module._run_in_parts(built, None, None, batch)
	except torch.cuda.OutOfMemoryError:
		assert built.halvings == module._MAX_HALVINGS
		assert sum(n > fits for n in tried) == module._MAX_HALVINGS + 1
		return

	assert torch.equal(torch.stack(scored, dim=1), expected)
	assert built.halvings <= module._MAX_HALVINGS

	n_failed = sum(n > fits for n in tried)
	tried.clear()
	module._run_in_parts(built, None, None, batch)
	assert max(tried) <= fits and (n_failed > 0) == (built.halvings > 0)
