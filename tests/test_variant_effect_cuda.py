"""Tests of `cherimoya.variant_effect` on a GPU: the Triton kernels of the fast
path against the same method in float64, one variant at a time, those of the
exact path against the model in float64, and the function around them.
"""

import warnings

import numpy
import pandas
import pytest
import torch
import torch.nn.functional as F

from cherimoya import Cherimoya
from cherimoya import _variant_effect_engine as engine
from cherimoya import _variant_effect_exact as exact_kernels
from cherimoya import variant_effect as module
from cherimoya.cheri import CONV_NORM_EPS
from cherimoya.variant_effect import variant_effect

from . import deep_lift_shap_engine_helpers as tiny


pytestmark = [pytest.mark.cuda, pytest.mark.triton]

WINDOW = 512
LENGTH = 1024
KERNEL_ERROR_MAX = 5e-3


def _model(n_filters=64, n_layers=3, expansion=2, signal_groups=None,
	n_control_tracks=0):
	"""A model in which half of the last block's hidden units, those the engine
	leaves out, do nothing."""

	model = Cherimoya(n_filters=n_filters, n_layers=n_layers,
		expansion=expansion, signal_groups=signal_groups,
		n_control_tracks=n_control_tracks, compile=False, random_state=0)
	tiny.redraw_weights(model, 0)
	n = max(1, expansion*n_filters // 2 // engine.HIDDEN_ROWS
		) * engine.HIDDEN_ROWS
	with torch.no_grad():
		model.blocks[-1].linear2.weight[:, n:] = 0
	return model


def _gelu(x):
	return F.gelu(x, approximate="tanh")


def _conv(x, w, dilation):
	x = F.pad(x, (0, 0, dilation, dilation))
	n = len(x) - 2 * dilation
	return x[:n]*w[0] + x[dilation:dilation + n]*w[1] + x[2*dilation:]*w[2]


class _Slow:
	"""The engine's method in float64 on the CPU, for one reference."""

	def __init__(self, model, group, codes, in_window):
		C = model.n_filters
		linear = model.linear.weight.detach().double()[:, :C]
		self.linear = linear.mean(dim=0) if group is None else linear[group]
		self.C, self.in_window, self.trimming = C, in_window, model.trimming
		self.iconv = model.iconv.weight.detach().double()
		self.bias = model.iconv.bias.detach().double()
		self.reach = engine.reach(model)
		self.codes, self.blocks = codes, []

		x = self.stem(codes)
		rows, L = engine.STATS_ROWS, len(codes)
		around = in_window // (2 * rows)
		self.x0 = x
		for block in model.blocks:
			w, w1, w2 = (w.detach().double() for w in (block.conv.conv_weight,
				block.linear1.weight, block.linear2.weight))
			y = _conv(x, w, block.dilation)
			near = [y[max(0, (k - around)*rows):(k + around + 1)*rows]
				for k in range((L + rows - 1) // rows)]
			mean = torch.stack([z.mean() for z in near])
			var = torch.stack([z.var(unbiased=False) for z in near]
				) + CONV_NORM_EPS
			k = torch.arange(L) // rows
			y0 = y - mean[k, None]
			z = (y0 * var[k, None].rsqrt()) @ w1.t()
			self.blocks.append((block.dilation, w, w1, w2 * block.residual_scale,
				x, y, y0, z, var))
			x = x + _gelu(z) @ self.blocks[-1][3].t()
		self.x = x

	def stem(self, codes):
		X = (codes[None] == torch.arange(4)[:, None]).double()
		return _gelu(F.conv1d(X[None], self.iconv, self.bias,
			padding=self.iconv.shape[2] // 2)[0].t())

	def effect(self, v, n_ref, alt, width):
		"""The change in the log-count and the features, for a variant in a
		batch whose longest alternate allele has `width` characters."""

		n_alt, features = len(alt), []
		shift, L = n_alt - n_ref, len(self.codes) + n_alt - n_ref
		p = torch.arange(L)
		m = torch.where(p < v + n_alt, p.clamp(max=v), p - shift)
		x = self.stem(torch.cat([self.codes[:v], alt, self.codes[v + n_ref:]]))
		reach = self.iconv.shape[2] // 2
		for dilation, w, w1, w2, x0, y, y0, z, var in self.blocks:
			reach += dilation
			var = var[v // engine.STATS_ROWS]
			dy = _conv(x, w, dilation) - y[m]

			# The sum of the centered convolution over the reference is zero,
			# and that of its square is the variance times the count.
			n = self.in_window * self.C
			total = dy.sum() + y0[m].sum() - y0.sum()
			square = (dy*dy + 2*dy*y0[m]).sum() + (y0[m]**2).sum() - (y0**2
				).sum() + (var - CONV_NORM_EPS) * n
			n += shift * self.C
			mean = total / n
			rstd = (square / n - mean * mean + CONV_NORM_EPS).rsqrt()
			drstd = rstd - var.rsqrt()
			features += [mean * var.rsqrt(), drstd * var.sqrt()]

			dz = ((dy - mean) * rstd + y0[m] * drstd) @ w1.t()
			change = (_gelu(z[m] + dz) - _gelu(z[m])) @ w2.t()
			if w is not self.blocks[-1][1]:
				change[:v - reach] = 0
				change[v + reach + width:] = 0
			x = x + change

			# Every position outside of the window stays the reference's, here
			# with the reference's own output of this block.
			x = x - x0[m] + (x0 + _gelu(z) @ w2.t())[m]

		start = v - self.in_window // 2 + self.trimming
		end = start + self.in_window - 2 * self.trimming
		before = self.x[start:end].mean(dim=0) @ self.linear
		return x[start:end + shift].mean(dim=0) @ self.linear - before, features


def _variants(codes, positions, indels, seed=0):
	"""(position, length of REF, ALT) of random variants."""

	rng = numpy.random.RandomState(seed)
	for v in positions:
		if not indels:
			yield v, 1, (codes[v:v + 1] + rng.randint(1, 4)) % 4
			continue
		for n_ref, n_alt in ((1, 5), (4, 1), (2, 2), (50, 1), (1, 50), (7, 12)):
			yield v, n_ref, torch.from_numpy(rng.randint(0, 4, n_alt)
				).to(torch.uint8)


def _compare(model, indels, group=0, n_references=2):
	codes = tiny.random_onehot(n_references, LENGTH, 0).argmax(dim=1
		).to(torch.uint8)
	device = torch.device("cuda")
	assert engine.supports(model, WINDOW, device) is None
	built = engine.Engine(model, group, WINDOW, device)
	positions = [WINDOW//2, 300, 511, 512, 700, LENGTH - WINDOW//2]
	rows, alts, theirs = [], [], []
	width = 50 if indels else 1
	for r in range(n_references):
		slow = _Slow(model, group, codes[r], WINDOW)
		for v, n_ref, alt in _variants(codes[r], positions, indels):
			rows.append((r, v, n_ref, len(alt)))
			alts.append(F.pad(alt, (0, width - len(alt))))
			theirs.append(slow.effect(v, n_ref, alt, width))

	table = torch.tensor(rows, dtype=torch.int32, device=device)
	(effects, features), = built.run(codes.to(device), [(table,
		torch.stack(alts).to(device))])
	theirs_ = torch.stack([y for y, _ in theirs])
	features_ = torch.tensor([f for _, f in theirs], dtype=torch.float64)
	error = lambda a, b: float((a.double().cpu() - b).norm() / b.norm())
	assert error(effects, theirs_) <= KERNEL_ERROR_MAX
	for i in range(features_.shape[1]):
		assert error(features[:, i], features_[:, i]) <= KERNEL_ERROR_MAX


@pytest.mark.parametrize("n_filters, expansion", [(16, 2), (64, 2), (128, 2),
	(256, 2), (32, 1)])
@pytest.mark.parametrize("indels", [False, True])
def test_the_kernels_match_float64(n_filters, expansion, indels):
	_compare(_model(n_filters, expansion=expansion), indels)


@pytest.mark.parametrize("n_layers", [1, 2, 4])
def test_the_number_of_blocks(n_layers):
	_compare(_model(n_layers=n_layers), True)


@pytest.mark.parametrize("group", [0, 1, None])
def test_groups_and_control_tracks(group):
	_compare(_model(signal_groups=[1, 2], n_control_tracks=2), True, group)


def test_the_chunks_do_not_matter(monkeypatch):
	monkeypatch.setattr(engine, "CHUNK", 5)
	_compare(_model(), True)


def test_references_cover_every_variant():
	built = engine.Engine(_model(), 0, WINDOW, torch.device("cuda"))
	rng = numpy.random.RandomState(0)
	limit = 60000
	positions = numpy.sort(rng.randint(built.edge, limit - built.edge, 3000))
	for length in engine.LENGTHS:
		starts, firsts = built.pack(positions, length, limit)
		assert firsts[0] == 0 and firsts[-1] == 3000
		assert starts.min() >= 0 and starts.max() + length <= limit
		n = numpy.diff(firsts)
		assert n.min() > 0
		v = positions - numpy.repeat(starts, n)
		assert v.min() >= built.edge and v.max() <= length - built.edge


@pytest.fixture
def few_variants(monkeypatch):
	"""The fast path is tried on few variants, whatever its speed."""

	monkeypatch.setattr(module, "_N_FIT", 500)
	monkeypatch.setattr(module, "_N_CHECK", 200)
	monkeypatch.setattr(module, "_FAST_MIN_VARIANTS", 1000)
	monkeypatch.setattr(module, "_fast_is_faster", lambda *args: True)


@pytest.fixture(scope="module")
def data():
	"""A model, a genome of three chromosomes, one of them shorter than any
	reference, and variants all over it, which include alleles above 50 bp."""

	rng = numpy.random.RandomState(0)
	genome, rows = {}, []
	for name, length in ("chr1", 9000), ("chr2", 5000), ("chr3", 1100):
		codes = rng.randint(0, 4, length)
		text = "".join("ACGT"[c] for c in codes)
		genome[name] = F.one_hot(torch.from_numpy(codes), 4).t().to(torch.int8)
		for i in range(1500 if length > 2000 else 20):
			pos = rng.randint(WINDOW, length - WINDOW)
			n_ref, n_alt = (1, 1) if i % 5 else rng.randint(1, 60, 2)
			alt = "".join(rng.choice(list("ACGT"), n_alt))
			if alt != text[pos - 1:pos - 1 + n_ref]:
				rows.append((name, pos, text[pos - 1:pos - 1 + n_ref], alt))
	variants = pandas.DataFrame(rows, columns=["CHROM", "POS", "REF", "ALT"])
	return _model(), variants.sample(frac=1, random_state=0), genome


def _relative(a, b):
	return float((a - b).norm() / b.norm())


def test_the_paths_agree(data, few_variants, monkeypatch):
	model, variants, genome = data
	kwargs = {"in_window": WINDOW, "device": "cuda"}
	exact, kept_ = variant_effect(model, variants, genome, fast=False, **kwargs)

	taken, fast = [], module._fast
	monkeypatch.setattr(module, "_fast", lambda *args: taken.append(
		fast(*args)) or taken[-1])
	with warnings.catch_warnings():
		warnings.simplefilter("error", RuntimeWarning)
		effects, kept = variant_effect(model, variants, genome, **kwargs)

	assert taken[0] is not None
	pandas.testing.assert_frame_equal(kept, kept_)
	rest = torch.tensor(((kept.REF.str.len() > engine.MAX_ALLELE)
		| (kept.ALT.str.len() > engine.MAX_ALLELE) | (kept.CHROM == "chr3")
		).tolist())
	assert rest.any()
	assert torch.allclose(effects[rest], exact[rest], atol=1e-4)
	assert _relative(effects[~rest], exact[~rest]) <= module._MAX_ERROR


@pytest.mark.parametrize("wrong", ["values", "nan", "raises"])
def test_a_wrong_fast_path_is_not_used(data, few_variants, monkeypatch, wrong):
	model, variants, genome = data
	kwargs = {"in_window": WINDOW, "device": "cuda"}
	exact = variant_effect(model, variants, genome, fast=False, **kwargs)[0]
	run = engine.Engine.run

	def broken(self, *args):
		if wrong == "raises":
			raise torch.OutOfMemoryError("no memory")
		return [(torch.randn_like(y) if wrong == "values" else y * float("nan"),
			f) for y, f in run(self, *args)]

	monkeypatch.setattr(engine.Engine, "run", broken)
	with pytest.warns(RuntimeWarning, match="using the exact path"):
		effects, _ = variant_effect(model, variants, genome, **kwargs)
	assert torch.equal(effects, exact)


def test_smaller_batches_after_running_out_of_memory(data, few_variants,
	monkeypatch):
	"""The halves hold every variant once, in order, down to a part of the
	variants of one reference."""

	model, variants, genome = data
	kwargs = {"in_window": WINDOW, "device": "cuda"}
	expected = variant_effect(model, variants, genome, **kwargs)[0]
	run, sizes, failures = module._run, [], []

	def limited(built, table, which, batch):
		n = batch[2][-1] - batch[2][0]
		if n > 100:
			failures.append(n)
			raise torch.cuda.OutOfMemoryError("no memory")
		sizes.append(n)
		return run(built, table, which, batch)

	monkeypatch.setattr(module, "_run", limited)
	with warnings.catch_warnings():
		warnings.simplefilter("error", RuntimeWarning)
		effects = variant_effect(model, variants, genome, **kwargs)[0]
	assert len(sizes) > len(failures) > 0
	assert torch.allclose(effects, expected, atol=1e-3)


def test_the_exact_path_is_used_when_it_is_faster(data, few_variants,
	monkeypatch):
	model, variants, genome = data
	monkeypatch.setattr(module, "_fast_is_faster", lambda *args: False)
	kwargs = {"in_window": WINDOW, "device": "cuda"}
	with warnings.catch_warnings():
		warnings.simplefilter("error", RuntimeWarning)
		effects = variant_effect(model, variants, genome, **kwargs)[0]
	assert torch.equal(effects, variant_effect(model, variants, genome,
		fast=False, **kwargs)[0])


def _exact_errors(model, group=0):
	"""The errors of the exact path's kernels and of the model's own on a GPU, on
	the log-counts of sequences of mixed lengths, against float64 on the CPU."""

	device = torch.device("cuda")
	assert exact_kernels.supports(model, device) is None
	lengths = torch.tensor([512, 500, 561, 512, 463, 528])
	codes = torch.from_numpy(numpy.random.RandomState(0).randint(0, 5,
		(len(lengths), int(lengths.max())))).to(torch.uint8)
	codes[torch.arange(codes.shape[1]) >= lengths[:, None]] = 4
	ours = exact_kernels.LogCounts(model, group, device)(codes.to(device),
		lengths.to(device)).double().cpu()

	def predict(model, dtype):
		y = []
		for row, n in zip(codes, lengths):
			X = (row[None, :n] == torch.arange(4)[:, None])[None].to(
				model.iconv.weight.device, dtype)
			X_ctl = (X.new_zeros(1, model.n_control_tracks, int(n))
				if model.n_control_tracks else None)
			with torch.no_grad():
				y.append(model(X, X_ctl)[1][0].double().cpu())
		y = torch.stack(y)
		return y.mean(dim=1) if group is None else y[:, group]

	models = predict(model.cuda().eval(), torch.float32)

	# The model averages over positions in float32 before the count head.
	model = model.cpu().double()
	model.linear.float()
	theirs = predict(model, torch.float64)
	return [_relative(y - theirs.mean(), theirs - theirs.mean())
		for y in (ours, models)]


@pytest.mark.parametrize("n_filters, expansion, n_layers", [(16, 2, 3),
	(32, 1, 3), (64, 2, 1), (128, 2, 4), (256, 2, 3)])
def test_the_exact_kernels_match_float64(n_filters, expansion, n_layers):
	ours, models = _exact_errors(_model(n_filters, n_layers, expansion))
	assert ours <= min(models, 1e-2)


@pytest.mark.parametrize("group", [0, 1, None])
def test_the_exact_kernels_with_groups_and_control_tracks(group):
	ours, models = _exact_errors(_model(signal_groups=[1, 2],
		n_control_tracks=2), group)
	assert ours <= min(models, 1e-2)


def test_the_exact_kernels_past_32_bits_of_values():
	"""The last sequences of a batch whose activations have more than 2**31
	values are predicted as they are in a small batch."""

	torch.cuda.empty_cache()
	if torch.cuda.mem_get_info()[0] < 30e9:
		pytest.skip("needs 30 GB of free GPU memory")

	C, L, n = 128, 2114, 64
	N = 2**31 // (L * C) + n
	assert (N - n + 1) * L * C > 2**31
	device = torch.device("cuda")
	g = torch.Generator(device="cuda").manual_seed(0)
	codes = torch.randint(0, 4, (N, L), generator=g, device=device,
		dtype=torch.uint8)
	lengths = torch.randint(L - 50, L + 1, (N,), generator=g, device=device)
	codes[torch.arange(L, device=device) >= lengths[:, None]] = 4

	predict = exact_kernels.LogCounts(_model(C, 2), 0, device)
	few = predict(codes[-n:], lengths[-n:])
	assert float(few.std()) > 0
	assert torch.equal(predict(codes, lengths)[-n:], few)


@pytest.mark.parametrize("why", ["filters", "hook", "overflow", "memory"])
def test_the_exact_path_without_its_kernels(data, monkeypatch, why):
	"""A model that the kernels do not take, whose activations overflow
	float16, or whose kernels do not fit the GPU's shared memory is scored by
	its own operations."""

	model, variants, genome = data
	some, taken = variants.iloc[:60], []
	by_length = module._exact_by_length
	monkeypatch.setattr(module, "_exact_by_length",
		lambda *args, **kwargs: taken.append(1) or by_length(*args, **kwargs))
	if why == "filters":
		model = _model(n_filters=48)
	else:
		model = _model()
	if why == "memory":
		def fail(*args):
			raise module.OutOfResources("shared memory", 2, 1)

		monkeypatch.setattr(exact_kernels.LogCounts, "__call__", fail)
	if why == "hook":
		model.blocks[0].register_forward_hook(lambda *args: None)
	if why == "overflow":
		with torch.no_grad():
			model.blocks[0].linear1.weight.mul_(1e6)
			model.blocks[0].linear2.weight.mul_(1e-6)

	ours, theirs = (variant_effect(model, some, genome, in_window=WINDOW,
		device=device)[0] for device in ("cuda", "cpu"))
	assert len(taken) > 0
	assert torch.isfinite(ours).all()
	assert _relative(ours, theirs) <= 0.05


def test_the_exact_path_matches_the_cpu(data):
	"""Autocasting is turned off."""

	model, variants, genome = data
	some = variants.iloc[:100]
	with torch.autocast("cuda", dtype=torch.bfloat16):
		ours = variant_effect(model, some, genome, in_window=WINDOW,
			device="cuda", fast=False)[0]
	theirs = variant_effect(model, some, genome, in_window=WINDOW,
		device="cpu")[0]
	assert _relative(ours, theirs) <= 0.01


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_a_gpu_that_is_not_the_current_one(data, few_variants):
	model, variants, genome = data
	theirs, ours = (variant_effect(model, variants, genome, in_window=WINDOW,
		device=device)[0] for device in ("cuda:0", "cuda:1"))
	assert torch.cuda.current_device() == 0
	assert _relative(ours, theirs) <= 1e-3
