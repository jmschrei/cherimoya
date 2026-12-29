"""Tests of `cherimoya._saturation_mutagenesis_engine` on the CPU, against the
forward pass of the tiny models of `deep_lift_shap_engine_helpers` in float64.

Errors are of the change in a prediction that each edit makes, as the L2 norm
of the difference over that of the change.
"""

import pytest
import torch

from cherimoya import cheri
from cherimoya import _saturation_mutagenesis_engine as engine

from . import deep_lift_shap_engine_helpers as tiny


EXACT_MAX = 1e-9
WINDOW_MAX = 5e-3


@pytest.fixture(autouse=True)
def float64_normalization(monkeypatch):
	"""The CPU normalization, which computes in float32, in the dtype of its
	input."""

	def conv_norm(x, w, dilation, eps=cheri.CONV_NORM_EPS):
		return torch.nn.functional.layer_norm(cheri._cheri_conv(x, w, dilation),
			x.shape[1:], eps=eps)

	monkeypatch.setattr(cheri, "_cheri_conv_norm_cpu", conv_norm)


def _edited(X, characters, positions):
	rows = torch.arange(len(characters))
	V = X.repeat(len(characters), 1, 1)
	V[rows, :, positions] = 0
	V[rows, characters, positions] = 1
	return V


def _forward(model, X):
	"""The model's predictions, with all-zero control tracks."""

	X = X.to(model.iconv.weight.dtype)
	controls = ()
	if model.n_control_tracks > 0:
		controls = (X.new_zeros(len(X), model.n_control_tracks, X.shape[-1]),)

	with torch.no_grad():
		return model(X, *controls)


def _relative(ours, theirs):
	return float((ours.double() - theirs).norm() / theirs.norm())


def _effects(model, X, first, last, exact, dtype=torch.float64):
	"""Errors of the profiles and log-counts for all edits of [first, last)."""

	weights = engine._Weights(model.to(dtype), slice(None), slice(None), "cpu")
	reference = engine._Reference(weights, X, True, False)
	positions = torch.arange(first, last).repeat_interleave(3)
	characters = (reference.base[positions]
		+ torch.arange(1, 4).repeat(last - first)) % 4

	with torch.no_grad():
		profiles, logcounts, scores = engine._effects_torch(reference,
			positions, characters, first, last, exact=exact)

	oracle = tiny.enable_float64(model.double())
	profile0, logcounts0 = _forward(oracle, X[None])
	profile, logcount = _forward(oracle, _edited(X, characters, positions))
	assert scores.shape == (len(positions),)
	return (_relative(profiles - reference.profile, profile - profile0),
		_relative(logcounts - reference.logcounts, logcount - logcounts0))


@pytest.mark.parametrize("config", ["A", "B"])
@pytest.mark.parametrize("where", ["left", "middle", "right"])
def test_the_whole_sequence_as_window_is_exact(config, where):
	X = tiny.sequences(config)[0]
	first = {"left": 0, "middle": 100, "right": X.shape[-1] - 4}[where]
	errors = _effects(tiny.tiny_model(config), X, first, first + 4, True)
	assert max(errors) <= EXACT_MAX


@pytest.mark.parametrize("config", ["A", "B", "C"])
@pytest.mark.parametrize("where", ["left", "middle", "right"])
def test_a_window_is_close(config, where):
	X = tiny.sequences(config)[0]
	first = {"left": 0, "middle": 100, "right": X.shape[-1] - 4}[where]
	errors = _effects(tiny.tiny_model(config), X, first, first + 4, False)
	assert max(errors) <= WINDOW_MAX


def test_the_fields_carry_what_happens_outside_of_the_window():
	"""Without them, the positions outside of the window do not change."""

	X, model = tiny.sequences("A")[0], tiny.tiny_model("A")
	close = _effects(model, X, 100, 104, False)

	original = engine._Reference.__init__

	def without_fields(self, *args):
		original(self, *args)
		for block in self.blocks:
			for name in "fields", "sums", "products", "gram":
				block[name] = torch.zeros_like(block[name])
		self.fields = torch.zeros_like(self.fields)
		self.field_logcounts = torch.zeros_like(self.field_logcounts)
		self.field_profiles = torch.zeros_like(self.field_profiles)

	with pytest.MonkeyPatch.context() as patch:
		patch.setattr(engine._Reference, "__init__", without_fields)
		broken = _effects(tiny.tiny_model("A"), X, 100, 104, False)

	assert broken[1] > 10 * close[1]


@pytest.mark.parametrize("trimming", [0, 10, 127])
def test_any_trimming(trimming):
	"""The heads' window at the ends of the sequence, and one narrower than
	what the edits reach or than the distance to them."""

	X, model = tiny.sequences("A")[0], tiny.tiny_model("A")
	model.trimming = trimming
	for first in 0, 126, 252:
		assert max(_effects(model, X, first, first + 4, True)) <= EXACT_MAX


def test_an_edit_too_far_from_the_heads_to_reach_them():
	"""The heads read only what the normalization carries to them."""

	X, model = tiny.sequences("A")[0], tiny.tiny_model("A")
	model.trimming = 120
	assert max(_effects(model, X, 0, 4, False)) <= 10 * WINDOW_MAX


@pytest.mark.parametrize("start, end", [(0, None), (37, 90), (255, 256)])
def test_run_yields_every_edit_once_and_then_the_exact_ones(start, end):
	X, model = tiny.sequences("A")[0], tiny.tiny_model("A")
	batches = list(engine.Engine(model).run(X, start, end))
	characters, positions, profile, logcounts = batches[0]
	assert characters is None and positions is None
	assert profile.shape == (1, 1, 256 - 2 * model.trimming)
	assert logcounts.shape == (1, 1)

	characters = torch.cat([batch[0] for batch in batches[1:]])
	positions = torch.cat([batch[1] for batch in batches[1:]])
	end = 256 if end is None else end
	edits = 4 * positions + characters
	n = 3 * (end - start)
	assert len(edits[:n].unique()) == n
	assert positions.min() == start and positions.max() == end - 1
	assert bool((X[characters, positions] == 0).all())

	n_exact = -(-n // 20)
	assert len(edits) == n + n_exact == n + len(edits[n:].unique())


def test_the_edits_run_again_have_the_largest_changes_in_the_statistics():
	X, model = tiny.sequences("A")[0], tiny.tiny_model("A")
	scores = []

	def recorded(*args, **kwargs):
		y = original(*args, **kwargs)
		if not kwargs.get("exact"):
			scores.append(y[2])
		return y

	original = engine._effects_torch
	with pytest.MonkeyPatch.context() as patch:
		patch.setattr(engine, "_effects_torch", recorded)
		batches = list(engine.Engine(model).run(X))[1:]

	scores = torch.cat(scores)
	edits = torch.cat([4 * p + c for c, p, *_ in batches])
	first, again = edits[:len(scores)], edits[len(scores):]
	chosen = torch.isin(first, again)
	assert scores[chosen].min() >= scores[~chosen].max()


@pytest.mark.parametrize("channels, groups", [(slice(0, 1), slice(0, 1)),
	(slice(1, 3), slice(1, 2))])
def test_a_subset_of_the_outputs(channels, groups):
	X, model = tiny.sequences("B")[0], tiny.tiny_model("B")
	every = list(engine.Engine(model).run(X, 90, 100))
	some = list(engine.Engine(model, channels, groups).run(X, 90, 100))
	counts = list(engine.Engine(model, channels, groups, profile=False).run(X,
		90, 100))
	for a, b, c in zip(every, some, counts):
		assert torch.allclose(a[2][:, channels], b[2], atol=1e-5)
		assert torch.allclose(a[3][:, groups], b[3], atol=1e-5)
		assert c[2] is None and torch.allclose(b[3], c[3], atol=1e-5)


def test_the_tf32_flags_are_restored():
	matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
	before = matmul.allow_tf32, cudnn.allow_tf32
	with pytest.raises(RuntimeError, match="inside"):
		with engine._without_tf32():
			assert not matmul.allow_tf32 and not cudnn.allow_tf32
			raise RuntimeError("inside")

	assert (matmul.allow_tf32, cudnn.allow_tf32) == before


def test_a_run_that_is_not_finished_leaves_the_tf32_flags():
	matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
	before = matmul.allow_tf32, cudnn.allow_tf32
	run = engine.Engine(tiny.tiny_model("A")).run(tiny.sequences("A")[0])
	for _ in range(2):
		next(run)
		assert (matmul.allow_tf32, cudnn.allow_tf32) == before


class _Subclass(engine.Cherimoya):
	pass


def _hooked(model):
	model.blocks[1].linear1.register_forward_hook(lambda *args: None)


def _other_block(model):
	model.blocks[0] = torch.nn.Identity()


class _Scaled(torch.nn.Linear):
	def forward(self, X):
		return 1.03 * super().forward(X)


def _other_layer(model):
	size = model.blocks[1].linear2.in_features, model.n_filters
	model.blocks[1].linear2 = _Scaled(*size, bias=False)


def _exact_gelu(model):
	model.igelu = torch.nn.GELU()


def _other_head(model):
	model.linear = torch.nn.Sequential(model.linear)


def _negative_trimming(model):
	model.trimming = -1


@pytest.mark.parametrize("change, reason", [(_hooked, "hook"),
	(_other_block, "CheriBlock"), (_other_layer, "layer of a block"),
	(_exact_gelu, "stem"), (_other_head, "head"),
	(_negative_trimming, "trimming")])
def test_supports_names_what_it_cannot_run(change, reason):
	model = tiny.tiny_model("A")
	assert engine.supports(model) is None
	change(model)
	assert reason in engine.supports(model)
	with pytest.raises(ValueError, match=reason):
		engine.Engine(model)


def test_supports_only_cherimoya():
	subclass = _Subclass(n_filters=16, n_layers=2, compile=False)
	no_blocks = engine.Cherimoya(n_filters=16, n_layers=0, compile=False)
	assert "not a Cherimoya" in engine.supports(subclass)
	assert "no blocks" in engine.supports(no_blocks)
