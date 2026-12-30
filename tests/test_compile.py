"""Tests for the `compile` opt-out kwarg on Cherimoya.

Background:
	Cherimoya's forward used to be decorated at class level with
	`@torch.compile(mode='max-autotune')`, which made it impossible to opt
	out of compilation without monkey-patching. The kwarg `compile=True`
	(default) preserves the old behavior; `compile=False` installs the
	eager `_forward_impl` as `self._forward_fn`. These tests check both
	back-compat and forward parity.
"""

import copy
import gc
import inspect

import pytest
import torch

from cherimoya import Cherimoya


def _tiny_kwargs(**overrides):
	base = dict(n_filters=8, n_layers=3, signal_groups=[1],
		n_control_tracks=0, verbose=False)
	base.update(overrides)
	return base


def _input_window_for(model):
	return 2 * model.trimming + 64


# ---------------------------------------------------------------------------

def test_default_compile_is_true():
	"""Constructing without specifying `compile` should leave compile on.
	This is the back-compat invariant: pre-existing user code that does
	`Cherimoya(...)` should behave exactly as it did before."""
	model = Cherimoya(**_tiny_kwargs())
	assert model._compile is True


def test_default_load_compiles(tmp_path):
	"""`Cherimoya.load(path)` with no `compile=` argument should also
	default to compile=True."""
	m = Cherimoya(**_tiny_kwargs())
	p = tmp_path / 'm.torch'
	m.save(str(p))
	loaded = Cherimoya.load(str(p))
	assert loaded._compile is True


def test_compile_default_value_in_signature():
	"""Lock the default to True so that an accidental flip to False in a
	future refactor would be caught loudly."""
	sig = inspect.signature(Cherimoya.__init__)
	assert sig.parameters['compile'].default is True

	sig = inspect.signature(Cherimoya.load)
	assert sig.parameters['compile'].default is True


def test_compile_mode_default_value_in_signature():
	"""compile_mode defaults to 'max-autotune' on both __init__ and load.
	The pre-2026-05 behavior was @torch.compile(mode='max-autotune'), so
	this keeps the default identical."""
	sig = inspect.signature(Cherimoya.__init__)
	assert sig.parameters['compile_mode'].default == 'max-autotune'

	sig = inspect.signature(Cherimoya.load)
	assert sig.parameters['compile_mode'].default == 'max-autotune'


# ---------------------------------------------------------------------------

def test_compile_false_skips_torch_compile(dynamo_enabled):
	"""With compile=False, `_forward_fn` should be the raw bound method,
	not a torch.compile wrapper. We check this by identity: the bound
	method `self._forward_impl` is a fresh object each access, so compare
	via `__func__` to its underlying function. The suite disables dynamo,
	under which `torch.compile` returns the method unwrapped, so this runs
	with it enabled; wrapping is lazy, so nothing compiles."""
	model = Cherimoya(**_tiny_kwargs(), compile=False)
	assert model._compile is False
	assert getattr(model._forward_fn, '__func__', None) is \
		Cherimoya._forward_impl

	compiled = Cherimoya(**_tiny_kwargs(), compile=True)
	assert getattr(compiled._forward_fn, '__func__', None) is not \
		Cherimoya._forward_impl


def test_compile_false_forward_runs():
	"""compile=False should produce a working eager forward."""
	model = Cherimoya(**_tiny_kwargs(), compile=False).eval()
	L = _input_window_for(model)
	X = torch.randn(2, 4, L)
	with torch.no_grad():
		y_prof, y_count = model(X)
	assert y_prof.shape[0] == 2
	assert y_count.shape[0] == 2
	assert torch.isfinite(y_prof).all()
	assert torch.isfinite(y_count).all()


def test_load_accepts_compile_kwarg(tmp_path):
	"""`Cherimoya.load(..., compile=False)` should round-trip parameters
	and produce a non-compiled model."""
	m = Cherimoya(**_tiny_kwargs()).eval()
	p = tmp_path / 'm.torch'
	m.save(str(p))

	loaded = Cherimoya.load(str(p), compile=False).eval()
	assert loaded._compile is False
	for (n1, p1), (n2, p2) in zip(m.named_parameters(),
								   loaded.named_parameters()):
		assert n1 == n2
		assert torch.equal(p1, p2)


# ---------------------------------------------------------------------------

def test_compile_mode_stored_on_instance():
	"""The mode passed in at construction is recorded on the instance so
	that downstream code (and tests) can inspect what was actually used."""
	m = Cherimoya(**_tiny_kwargs(),
		compile_mode='max-autotune-no-cudagraphs')
	assert m._compile_mode == 'max-autotune-no-cudagraphs'

	m_default = Cherimoya(**_tiny_kwargs())
	assert m_default._compile_mode == 'max-autotune'


def test_compile_mode_alternate_constructs_and_runs():
	"""Constructing with the no-cudagraphs variant should produce a
	working forward. This is the practical escape valve called out in
	the troubleshooting docs."""
	m = Cherimoya(**_tiny_kwargs(),
		compile_mode='max-autotune-no-cudagraphs').eval()
	L = _input_window_for(m)
	X = torch.randn(2, 4, L)
	with torch.no_grad():
		y_prof, y_count = m(X)
	assert torch.isfinite(y_prof).all()
	assert torch.isfinite(y_count).all()


def test_compile_mode_ignored_when_compile_false(dynamo_enabled):
	"""When compile=False, the mode string is recorded but not used.
	The forward should be the raw eager method, regardless of what
	compile_mode says."""
	m = Cherimoya(**_tiny_kwargs(), compile=False,
		compile_mode='max-autotune-no-cudagraphs')
	assert m._compile is False
	assert getattr(m._forward_fn, '__func__', None) is \
		Cherimoya._forward_impl


def test_load_accepts_compile_mode_kwarg(tmp_path):
	"""`Cherimoya.load(..., compile_mode=...)` should round-trip weights
	and record the requested mode."""
	m = Cherimoya(**_tiny_kwargs()).eval()
	p = tmp_path / 'm.torch'
	m.save(str(p))

	loaded = Cherimoya.load(str(p),
		compile_mode='max-autotune-no-cudagraphs').eval()
	assert loaded._compile is True
	assert loaded._compile_mode == 'max-autotune-no-cudagraphs'
	for (n1, p1), (n2, p2) in zip(m.named_parameters(),
								   loaded.named_parameters()):
		assert n1 == n2
		assert torch.equal(p1, p2)


# ---------------------------------------------------------------------------

RUNTIME_KNOBS = [("compile", False),
	("compile_mode", "max-autotune-no-cudagraphs")]


@pytest.mark.parametrize("knob,value", RUNTIME_KNOBS)
def test_runtime_knob_not_in_init_kwargs(knob, value):
	"""`_init_kwargs` is the explicit serializer used by `save`. Neither
	knob is architecture, so neither may leak into it -- otherwise a
	newly-trained checkpoint pins the choice and conflicts with the
	load-time kwarg."""

	model = Cherimoya(**_tiny_kwargs(), **{knob: value})
	assert knob not in model._init_kwargs()


@pytest.mark.parametrize("knob,value", RUNTIME_KNOBS)
def test_runtime_knob_not_in_saved_checkpoint(tmp_path, knob, value):
	"""The same invariant, observed at the on-disk format level."""

	m = Cherimoya(**_tiny_kwargs(), **{knob: value})
	p = tmp_path / 'm.torch'
	m.save(str(p))
	payload = torch.load(str(p), weights_only=True)

	assert knob not in payload['config']


# ---------------------------------------------------------------------------

def test_subclass_super_forward_resolution():
	"""A subclass that overrides forward and delegates to
	`super().forward(...)` should keep working. This is why `forward`
	stays as a class-level method (the thin trampoline) instead of being
	replaced on the instance."""

	class MyCheri(Cherimoya):
		def __init__(self, *args, **kwargs):
			super().__init__(*args, **kwargs)
			self.called = 0

		def forward(self, X, X_ctl=None):
			self.called += 1
			return super().forward(X, X_ctl)

	model = MyCheri(**_tiny_kwargs(), compile=False).eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L)
	with torch.no_grad():
		y_prof, y_count = model(X)
	assert model.called == 1
	assert torch.isfinite(y_prof).all()
	assert torch.isfinite(y_count).all()


@pytest.mark.parametrize("compiled", ["neither", "forward", "module"])
def test_a_copy_runs_its_own_weights(dynamo_enabled, compiled):
	model = Cherimoya(**_tiny_kwargs(n_layers=1), compile_mode="default",
		compile=compiled == "forward").eval()
	if compiled == "module":
		model.compile()
	X = torch.randn(1, 4, _input_window_for(model))

	with torch.no_grad():
		y = model(X)[1]
		copied = copy.deepcopy(model)
		copied.linear.bias += 5
		assert torch.allclose(copied(X)[1], y + 5, atol=1e-4)
		assert torch.allclose(model(X)[1], y, atol=1e-4)


def test_a_model_without_a_compiled_forward_can_be_copied():
	"""A subclass that overrides `forward` may drop the attribute."""

	model = Cherimoya(**_tiny_kwargs())
	del model._forward_fn
	assert torch.equal(copy.deepcopy(model).linear.weight, model.linear.weight)


_CUDA_KWARGS = dict(n_filters=32, n_layers=2)


def _build_pair(device, **overrides):
	"""Build two models with identical weights but different compile
	settings."""
	kwargs = _tiny_kwargs(**overrides)
	m_eager = Cherimoya(**kwargs, compile=False).to(device).eval()
	m_compiled = Cherimoya(**kwargs, compile=True).to(device).eval()
	m_compiled.load_state_dict(m_eager.state_dict())
	return m_eager, m_compiled


def _assert_close(a, b, atol=1e-4, rtol=1e-4):
	assert a.shape == b.shape
	assert torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol), (
		f"max abs diff = {(a.float() - b.float()).abs().max().item():.3e}, "
		f"atol={atol}, rtol={rtol}"
	)


@pytest.fixture
def dynamo_enabled(monkeypatch):
	"""Undo conftest's suite-wide dynamo opt-out for tests about dynamo.
	`torch.compile` reads the env var when it wraps the forward, so the
	model has to be built inside this fixture's scope."""
	monkeypatch.setenv("TORCHDYNAMO_DISABLE", "0")
	with torch._dynamo.config.patch(disable=False):
		torch._dynamo.reset()
		yield
	torch._dynamo.reset()


@pytest.mark.triton
def test_eval_forward_compiles_to_one_graph_cuda(dynamo_enabled):
	"""The eval-cache freshness check in `CheriBlock._cast_weights` reads
	`Tensor._version`, which torch 2.12's dynamo cannot compare without a
	graph break. A break inside the block loop sent all of `_forward_impl`
	to eager and compiled each block separately, once per dilation, until
	it hit the recompile limit."""
	from torch._dynamo.utils import counters

	counters.clear()

	torch.manual_seed(0)
	model = Cherimoya(**_tiny_kwargs(n_filters=32, n_layers=9)).cuda().eval()
	X = torch.randn(2, 4, _input_window_for(model), device='cuda')

	with torch.no_grad():
		model(X)

	assert counters['stats']['unique_graphs'] == 1


@pytest.mark.triton
def test_compiled_forward_sees_ema_swap_in_eval_cuda(dynamo_enabled):
	"""`model.eval(); ema.apply_shadow(model)` must run the compiled
	forward on the EMA weights, with no second `eval()` call. The
	reference is a second compiled model built on the EMA weights, since
	shifting every weight by 0.05 moves compiled-vs-eager drift past the
	parity tolerance; a stale cache instead lands on the pre-swap output,
	which here differs by ~1 in the counts."""
	from cherimoya.cherimoya import EMA

	torch.manual_seed(0)
	_, m_swapped = _build_pair('cuda', **_CUDA_KWARGS)
	ema = EMA(m_swapped)
	for p in ema.shadow.values():
		p.add_(0.05)

	L = _input_window_for(m_swapped)
	X = torch.randn(2, 4, L, device='cuda')

	with torch.no_grad():
		m_swapped(X)
		ema.apply_shadow(m_swapped)

		m_fresh = Cherimoya(**_tiny_kwargs(**_CUDA_KWARGS)).cuda()
		m_fresh.load_state_dict(m_swapped.state_dict())
		m_fresh.eval()

		y_swap_p, y_swap_c = [y.clone() for y in m_swapped(X)]
		y_fresh_p, y_fresh_c = [y.clone() for y in m_fresh(X)]

	_assert_close(y_swap_p, y_fresh_p)
	_assert_close(y_swap_c, y_fresh_c)


class _Wrapped(torch.nn.Module):
	def __init__(self, block):
		super().__init__()
		self.block = block

	def forward(self, X):
		return self.block(X)


def _edit_blocks_and_compare(model, X):
	"""Edit the block weights in place, then compare the predictions with
	those after `eval` has rebuilt every cache."""

	for name, p in model.named_parameters():
		if "linear1" in name:
			p.mul_(40)

	y = model(X)[0].clone()
	model.eval()
	_assert_close(y, model(X)[0])


@pytest.mark.triton
@pytest.mark.parametrize("wrap", [_Wrapped, torch.compile])
def test_wrapped_blocks_see_weight_edits_in_eval_cuda(dynamo_enabled, wrap):
	"""Compiled code trusts the weight caches, so the model has to find the
	stale ones of blocks inside other modules too."""

	model = Cherimoya(**_tiny_kwargs(**_CUDA_KWARGS), compile_mode="default")
	model.blocks = torch.nn.ModuleList([wrap(b) for b in model.blocks])
	model.cuda().eval()
	X = torch.randn(2, 4, _input_window_for(model), device="cuda")

	with torch.no_grad():
		model(X)
		_edit_blocks_and_compare(model, X)


@pytest.mark.triton
@pytest.mark.parametrize("no_grad", [torch.no_grad, torch.inference_mode])
def test_a_compiled_copy_sees_its_weight_edits_cuda(dynamo_enabled, no_grad):
	"""Weights copied in inference mode have no version counter."""

	model = Cherimoya(**_tiny_kwargs(**_CUDA_KWARGS), compile_mode="default"
		).cuda().eval()
	X = torch.randn(2, 4, _input_window_for(model), device="cuda")

	with no_grad():
		model(X)
		_edit_blocks_and_compare(copy.deepcopy(model), X)


@pytest.mark.parametrize("compile", [True, False])
def test_a_compiled_forward_runs_without_garbage_collection(compile):
	model = Cherimoya(**_tiny_kwargs(compile=compile))
	X = torch.zeros(1, 4, _input_window_for(model))
	seen = []

	def forward(X, X_ctl):
		seen.append(gc.isenabled())
		if X_ctl is not None:
			raise RuntimeError("failed")

	model._forward_fn = forward
	assert gc.isenabled()
	model(X)
	with pytest.raises(RuntimeError, match="failed"):
		model(X, X)
	assert seen == [not compile] * 2
	assert gc.isenabled()

	gc.disable()
	try:
		model(X)
		assert not gc.isenabled()
	finally:
		gc.enable()


@pytest.mark.triton
def test_evaluating_new_weights_records_no_new_cuda_graph(dynamo_enabled,
	monkeypatch):
	"""`fit` evaluates the model after every epoch."""

	recorded = []
	enter = torch.cuda.graph.__enter__
	monkeypatch.setattr(torch.cuda.graph, "__enter__",
		lambda self: (recorded.append(1), enter(self))[1])

	torch.manual_seed(0)
	model = Cherimoya(**_tiny_kwargs(n_filters=32,
		compile_mode='reduce-overhead')).cuda()
	eager = Cherimoya(**_tiny_kwargs(n_filters=32, compile=False)).cuda()
	X = torch.randn(2, 4, _input_window_for(model), device='cuda')

	counts = []
	for _ in range(5):
		model.train()
		with torch.no_grad():
			for p in model.parameters():
				p.add_(0.01 * torch.randn_like(p))
		model.eval()
		eager.load_state_dict(model.state_dict())
		eager.eval()
		with torch.no_grad():
			for _ in range(3):
				torch.compiler.cudagraph_mark_step_begin()
				y = [y_.clone() for y_ in model(X)]
			for y_, expected in zip(y, eager(X)):
				_assert_close(y_, expected)
		counts.append(len(recorded))

	assert counts[0] > 0
	assert counts[-1] == counts[0]
