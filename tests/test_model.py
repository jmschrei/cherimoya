"""Tests for the Cherimoya model construction and forward pass."""

import pytest
import torch

from cherimoya import Cherimoya


@pytest.fixture
def small_model_kwargs():
	return dict(n_filters=8, n_layers=3, signal_groups=[1], n_control_tracks=0,
		verbose=False)


def _input_window_for(model):
	"""Compute a valid input window length for `model`."""
	return 2 * model.trimming + 64


# --------- Construction ----------------------------------------------------

@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("grad", [True, False])
def test_model_without_blocks(training, grad):
	model = Cherimoya(n_filters=16, n_layers=0, signal_groups=[1],
		compile=False, verbose=False).train(training)
	with torch.set_grad_enabled(grad):
		y_profile, y_counts = model(torch.rand(2, 4, 600))
	assert y_profile.shape == (2, 1, 600 - 2 * model.trimming)
	assert y_counts.shape == (2, 1)


class _CustomBlock(torch.nn.Module):
	"""A block that shares nothing with `CheriBlock` but its shapes."""

	def __init__(self, n_filters, dilation):
		super().__init__()
		self.conv = torch.nn.Conv1d(n_filters, n_filters, 3,
			padding=dilation, dilation=dilation)

	def forward(self, X):
		return X + self.conv(X.transpose(1, 2)).transpose(1, 2)


class _CustomModel(Cherimoya):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.blocks = torch.nn.ModuleList([_CustomBlock(self.n_filters, 2**i)
			for i in range(self.n_layers)])


def test_a_model_with_custom_blocks_runs_in_both_modes(tmp_path,
	small_model_kwargs):
	"""The backbone customization that the architecture page describes."""

	model = _CustomModel(**small_model_kwargs, compile=False)
	X = torch.randn(2, 4, _input_window_for(model))
	y = model(X)

	model.eval()
	path = str(tmp_path / "custom.torch")
	model.save(path)
	loaded = _CustomModel.load(path, compile=False).eval()
	for y_hat in model(X), loaded(X):
		assert torch.allclose(y_hat[0], y[0])
		assert torch.allclose(y_hat[1], y[1])


def test_default_construction():
	model = Cherimoya(verbose=False)
	assert model.n_filters == 128
	assert model.n_layers == 9
	assert model.n_outputs == 1
	assert model.n_control_tracks == 0
	assert model.expansion == 2
	assert model.residual_scale == 0.15
	assert model.trimming == 46 + sum(2**i for i in range(9))


def test_residual_scale_propagates_to_blocks():
	model = Cherimoya(n_filters=8, n_layers=3, residual_scale=0.07,
		verbose=False)
	assert model.residual_scale == 0.07
	for block in model.blocks:
		assert block.residual_scale == 0.07


def test_residual_scale_round_trips_through_save_load(tmp_path):
	model = Cherimoya(n_filters=8, n_layers=2, residual_scale=0.42,
		verbose=False)
	path = tmp_path / "m.torch"
	model.save(str(path))
	loaded = Cherimoya.load(str(path), compile=False)
	assert loaded.residual_scale == 0.42
	for block in loaded.blocks:
		assert block.residual_scale == 0.42


def test_expansion_propagates_to_blocks():
	model = Cherimoya(n_filters=8, n_layers=2, expansion=3, verbose=False)
	for block in model.blocks:
		assert block.expansion == 3
		assert block.linear1.out_features == 24
		assert block.linear2.in_features == 24


def test_expansion_round_trips_through_save_load(tmp_path):
	model = Cherimoya(n_filters=8, n_layers=2, expansion=4, verbose=False)
	path = tmp_path / "m.torch"
	model.save(str(path))
	loaded = Cherimoya.load(str(path), compile=False)
	assert loaded.expansion == 4
	for block in loaded.blocks:
		assert block.linear1.out_features == 32


def test_custom_construction(small_model_kwargs):
	model = Cherimoya(**small_model_kwargs)
	assert model.n_filters == 8
	assert model.n_layers == 3
	assert len(model.blocks) == 3


def test_profile_head_and_control_tracks_shape():
	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1, 1],
		n_control_tracks=2, verbose=False)
	assert model.fconv.out_channels == 2
	assert model.fconv.in_channels == 8 + 2


# --------- signal_groups construction --------------------------------------

def test_signal_groups_default_is_single_unstranded():
	model = Cherimoya(n_filters=8, n_layers=2, verbose=False)
	assert model.signal_groups == [1]
	assert model.n_outputs == 1
	assert model.n_groups == 1
	assert model.lw0.shape == (1,)
	assert model.lw1.shape == (1,)


def test_signal_groups_grouped_pair():
	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1, 2],
		verbose=False)
	assert model.signal_groups == [1, 2]
	assert model.n_outputs == 3
	assert model.n_groups == 2
	assert model.fconv.out_channels == 3
	assert model.linear.out_features == 2
	assert model.lw0.shape == (2,)
	assert model.lw1.shape == (2,)


def test_signal_groups_stranded_pair_shares_one_count_prediction():
	"""A stranded ``(+, -)`` pair is one group, so the count head emits
	a single per-group prediction tying the two strands together."""

	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[2],
		verbose=False)
	assert model.n_outputs == 2
	assert model.n_groups == 1
	assert model.linear.out_features == 1
	assert model.lw1.shape == (1,)


def test_signal_groups_rejects_bad_values():
	with pytest.raises(ValueError, match="positive ints"):
		Cherimoya(n_filters=8, n_layers=2, signal_groups=[1, 0],
			verbose=False)
	with pytest.raises(ValueError, match="positive ints"):
		Cherimoya(n_filters=8, n_layers=2, signal_groups=[1, -1],
			verbose=False)


def test_signal_groups_rejects_empty_list():
	"""An empty signal_groups would construct a model with zero output
	channels — degenerate. The constructor must catch this at the
	boundary rather than letting Conv1d / Linear error 20 lines later
	with a less helpful message."""

	with pytest.raises(ValueError, match="non-empty"):
		Cherimoya(n_filters=8, n_layers=2, signal_groups=[], verbose=False)


def test_grouped_model_forward_loss_measures_integrate():
	"""End-to-end shape contract for a co-trained grouped model: the
	model's forward, the mixture loss, and the performance measures
	must all line up on the same ``signal_groups=[1, 2]`` config. This
	is what would catch a mismatch where, say, the count head was
	sized off n_outputs and the loss off n_groups."""

	from cherimoya.losses import _mixture_loss
	from cherimoya.performance import calculate_performance_measures

	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1, 2],
		verbose=False, compile=False).eval()
	L = _input_window_for(model)
	out_L = L - 2 * model.trimming

	X = torch.randn(4, 4, L)
	y = torch.randint(0, 5, (4, 3, out_L)).float()

	with torch.no_grad():
		y_hat_logits, y_hat_logcounts = model(X)

	assert y_hat_logits.shape == (4, 3, out_L)
	assert y_hat_logcounts.shape == (4, 2)

	profile_loss, count_loss = _mixture_loss(
		y, y_hat_logits, y_hat_logcounts, signal_groups=[1, 2])
	assert profile_loss.shape == (2,)
	assert count_loss.shape == (2,)
	assert torch.isfinite(profile_loss).all()
	assert torch.isfinite(count_loss).all()

	measures = calculate_performance_measures(
		y_hat_logits, y, y_hat_logcounts,
		measures=['count_pearson', 'count_mse'],
		signal_groups=[1, 2])
	assert measures['count_pearson'].shape == (2,)
	assert torch.isfinite(measures['count_pearson']).all()


def test_signal_groups_round_trips_through_save_load(tmp_path):
	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1, 2],
		verbose=False)
	path = tmp_path / "m.torch"
	model.save(str(path))
	loaded = Cherimoya.load(str(path), compile=False)
	assert loaded.signal_groups == [1, 2]
	assert loaded.n_outputs == 3
	assert loaded.n_groups == 2


@pytest.mark.parametrize("signal_groups,expected_lw0,expected_lw1", [
	([1],       (1,), (1,)),
	([1, 1, 1], (3,), (3,)),
	([1, 2],    (2,), (2,)),
	([2],       (1,), (1,)),
])
def test_lw0_lw1_shapes(signal_groups, expected_lw0, expected_lw1):
	"""Both `lw0` and `lw1` size with `len(signal_groups)` — every signal
	group contributes one profile-loss term and one count-loss term
	regardless of channel count, so the uncertainty weights are
	per-group on both sides of the Kendall-Gal combination."""

	model = Cherimoya(n_filters=8, n_layers=2,
		signal_groups=signal_groups, verbose=False)
	assert model.lw0.shape == expected_lw0
	assert model.lw1.shape == expected_lw1
	assert torch.allclose(model.lw0, torch.ones(*expected_lw0))
	assert torch.allclose(model.lw1, torch.ones(*expected_lw1))


@pytest.mark.parametrize("signal_groups", [
	[1],
	[1, 1, 1],
	[1, 2],
])
def test_lw0_lw1_save_load_round_trip(tmp_path, signal_groups):
	"""Save/load preserves lw0/lw1 shapes and values across all
	grouping shapes."""

	model = Cherimoya(n_filters=8, n_layers=2,
		signal_groups=signal_groups, verbose=False)
	with torch.no_grad():
		model.lw0.add_(torch.randn_like(model.lw0) * 0.1)
		model.lw1.add_(torch.randn_like(model.lw1) * 0.1)

	path = tmp_path / "m.torch"
	model.save(str(path))
	loaded = Cherimoya.load(str(path), compile=False)

	assert loaded.lw0.shape == model.lw0.shape
	assert loaded.lw1.shape == model.lw1.shape
	assert torch.allclose(loaded.lw0, model.lw0)
	assert torch.allclose(loaded.lw1, model.lw1)


def test_default_name_includes_filters_and_layers():
	model = Cherimoya(n_filters=12, n_layers=4, verbose=False)
	assert model.name == "cherimoya.12.4"


# --------- Forward pass ----------------------------------------------------

def test_forward_shape_no_controls(small_model_kwargs):
	model = Cherimoya(**small_model_kwargs).eval()
	L = _input_window_for(model)
	X = torch.randn(2, 4, L)
	y_profile, y_counts = model(X)
	assert y_profile.shape == (2, 1, L - 2 * model.trimming)
	assert y_counts.shape == (2, 1)


def test_forward_with_controls():
	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1],
		n_control_tracks=2, verbose=False).eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L)
	X_ctl = torch.randn(1, 2, L)
	y_profile, y_counts = model(X, X_ctl)
	assert y_profile.shape == (1, 1, L - 2 * model.trimming)
	assert y_counts.shape == (1, 1)


def test_forward_multi_output_per_track_counts():
	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1, 1, 1],
		n_control_tracks=0, verbose=False).eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L)
	y_profile, y_counts = model(X)
	assert y_profile.shape == (1, 3, L - 2 * model.trimming)
	assert y_counts.shape == (1, 3)


def test_forward_runs_on_default_device(device, small_model_kwargs):
	model = Cherimoya(**small_model_kwargs).to(device).eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L, device=device)
	y_profile, y_counts = model(X)
	assert y_profile.device.type == device
	assert y_counts.device.type == device


# --------- Save / load round-trip -----------------------------------------

def test_save_load_roundtrip_preserves_predictions(tmp_path, small_model_kwargs):
	model = Cherimoya(**small_model_kwargs).eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L)
	expected_profile, expected_counts = model(X)

	path = tmp_path / "model.torch"
	model.save(str(path))

	loaded = Cherimoya.load(str(path), compile=False).eval()
	assert loaded.n_filters == model.n_filters
	assert loaded.n_layers == model.n_layers
	got_profile, got_counts = loaded(X)
	assert torch.allclose(expected_profile, got_profile, atol=1e-6)
	assert torch.allclose(expected_counts, got_counts, atol=1e-6)


def test_save_payload_format(tmp_path, small_model_kwargs):
	model = Cherimoya(**small_model_kwargs)
	path = tmp_path / "model.torch"
	model.save(str(path))
	payload = torch.load(str(path), weights_only=True, map_location='cpu')
	assert isinstance(payload, dict)
	assert set(payload.keys()) == {'config', 'state_dict'}
	assert payload['config']['n_filters'] == small_model_kwargs['n_filters']


def test_saved_checkpoint_uses_legacy_conv_weight_keys(tmp_path,
	small_model_kwargs):
	"""The on-disk key set is a compatibility surface shared with every
	previously trained checkpoint and with installed versions of the
	package, so it is frozen even though the parameter has moved onto
	the ``conv`` submodule. `test_cheri.py` pins this for a lone block;
	this pins it for the artifact `save` actually writes."""

	model = Cherimoya(**small_model_kwargs)
	path = tmp_path / "model.torch"
	model.save(str(path))

	state_dict = torch.load(str(path), weights_only=True,
		map_location='cpu')['state_dict']

	conv_keys = [k for k in state_dict if 'conv_weight' in k]
	assert conv_keys == ['blocks.{}.conv_weight'.format(i)
		for i in range(model.n_layers)]

	assert [n for n, _ in model.named_parameters() if 'conv_weight' in n] == [
		'blocks.{}.conv.conv_weight'.format(i) for i in range(model.n_layers)]


def test_saved_checkpoint_reloads_without_mutating_the_payload(tmp_path,
	small_model_kwargs):
	"""`CheriBlock._load_from_state_dict` re-keys entries as it loads.
	It must do that to a copy: a caller holding the payload — to load it
	into a second model, or to inspect it afterwards — must not find its
	dict rewritten underneath it."""

	model = Cherimoya(**small_model_kwargs)
	path = tmp_path / "model.torch"
	model.save(str(path))
	payload = torch.load(str(path), weights_only=True, map_location='cpu')

	keys_before = list(payload['state_dict'].keys())

	fresh = Cherimoya(**small_model_kwargs)
	fresh.load_state_dict(payload['state_dict'])
	assert list(payload['state_dict'].keys()) == keys_before

	again = Cherimoya(**small_model_kwargs)
	again.load_state_dict(payload['state_dict'])
	assert torch.equal(again.blocks[0].conv.conv_weight,
		model.blocks[0].conv.conv_weight)


def test_load_to_specified_device(tmp_path, small_model_kwargs, device):
	model = Cherimoya(**small_model_kwargs)
	path = tmp_path / "model.torch"
	model.save(str(path))
	loaded = Cherimoya.load(str(path), device=device, compile=False)
	param = next(loaded.parameters())
	assert param.device.type == device


# --------- Inference fast-path invariants ---------------------------------

def test_model_no_grad_matches_grad_cpu(small_model_kwargs):
	"""On CPU the model takes the same code path regardless of grad
	state — verify that explicitly so the merge of an inference-only
	kernel doesn't accidentally divert CPU through a different
	branch."""

	model = Cherimoya(**small_model_kwargs).eval()
	L = _input_window_for(model)
	X = torch.randn(2, 4, L)

	y_profile_grad, y_counts_grad = model(X)
	with torch.no_grad():
		y_profile_ng, y_counts_ng = model(X)

	assert torch.allclose(y_profile_grad.detach(), y_profile_ng,
		atol=1e-6, rtol=1e-5)
	assert torch.allclose(y_counts_grad.detach(), y_counts_ng,
		atol=1e-6, rtol=1e-5)


def test_model_save_load_predictions_match_under_no_grad(tmp_path,
	small_model_kwargs):
	"""The inference-time entry point is: load a saved model, set
	`.eval()`, run forward under `torch.no_grad()`. This is exactly the
	combination a separate inference kernel would dispatch under, so the
	round-trip must produce the same predictions as a grad-enabled
	forward on the unloaded model. Tight tolerance is required because
	users rely on saved checkpoints being numerically stable."""

	model = Cherimoya(**small_model_kwargs).eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L)

	expected_profile, expected_counts = model(X)

	path = tmp_path / "model.torch"
	model.save(str(path))
	loaded = Cherimoya.load(str(path), compile=False).eval()

	with torch.no_grad():
		got_profile, got_counts = loaded(X)

	assert torch.allclose(expected_profile, got_profile, atol=1e-6)
	assert torch.allclose(expected_counts, got_counts, atol=1e-6)


def test_model_no_grad_matches_grad_with_controls():
	"""Same parity check, exercising the control-tracks branch of the
	forward where the inference path's residual layout could in
	principle differ."""

	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1],
		n_control_tracks=2, verbose=False).eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L)
	X_ctl = torch.rand(1, 2, L)

	y_profile_grad, y_counts_grad = model(X, X_ctl)
	with torch.no_grad():
		y_profile_ng, y_counts_ng = model(X, X_ctl)

	assert torch.allclose(y_profile_grad.detach(), y_profile_ng,
		atol=1e-6, rtol=1e-5)
	assert torch.allclose(y_counts_grad.detach(), y_counts_ng,
		atol=1e-6, rtol=1e-5)


def test_model_small_n_filters_works_under_no_grad():
	"""With n_filters=8 and expansion=1, the per-block hidden width is 8
	— below the multiple-of-16 constraint that a fused inference kernel
	may impose. Such configurations must transparently fall back."""

	model = Cherimoya(n_filters=8, n_layers=2, expansion=1, signal_groups=[1],
		n_control_tracks=0, verbose=False).eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L)

	with torch.no_grad():
		y_profile, y_counts = model(X)

	assert y_profile.shape == (1, 1, L - 2 * model.trimming)
	assert y_counts.shape == (1, 1)
	assert torch.isfinite(y_profile).all()
	assert torch.isfinite(y_counts).all()


@pytest.mark.cuda
@pytest.mark.triton
def test_model_no_grad_matches_grad_cuda():
	"""GPU parity at the model level. The inference path of an
	individual CheriBlock is correctness-checked in test_cheri.py; this
	test validates that stacking multiple blocks plus the head layers
	does not compound errors past the 1e-4 budget for fp32 inputs."""

	model = Cherimoya(n_filters=32, n_layers=3, signal_groups=[1],
		n_control_tracks=0, verbose=False).cuda().eval()
	L = _input_window_for(model)
	X = torch.randn(2, 4, L, device='cuda')

	y_profile_grad, y_counts_grad = model(X)
	with torch.no_grad():
		y_profile_ng, y_counts_ng = model(X)

	prof_diff = (y_profile_grad - y_profile_ng).abs().max().item()
	count_diff = (y_counts_grad - y_counts_ng).abs().max().item()
	assert prof_diff <= 1e-4, f"profile diverged: max-abs-diff={prof_diff}"
	assert count_diff <= 1e-4, f"counts diverged: max-abs-diff={count_diff}"


@pytest.mark.cuda
@pytest.mark.triton
def test_model_save_load_no_grad_matches_grad_cuda(tmp_path):
	"""The full inference workflow on GPU: build, save, reload, eval,
	predict under no_grad. Must match the grad-enabled forward of the
	original (unloaded) model within tight tolerance — this is the
	contract trained checkpoints depend on."""

	model = Cherimoya(n_filters=32, n_layers=3, signal_groups=[1],
		n_control_tracks=0, verbose=False).cuda().eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L, device='cuda')

	expected_profile, expected_counts = model(X)

	path = tmp_path / "model.torch"
	model.save(str(path))
	loaded = Cherimoya.load(str(path), device='cuda', compile=False).eval()

	with torch.no_grad():
		got_profile, got_counts = loaded(X)

	prof_diff = (expected_profile - got_profile).abs().max().item()
	count_diff = (expected_counts - got_counts).abs().max().item()
	assert prof_diff <= 1e-4, f"profile diverged after save/load: {prof_diff}"
	assert count_diff <= 1e-4, f"counts diverged after save/load: {count_diff}"


@pytest.mark.cuda
@pytest.mark.triton
def test_cherimoya_backward_matches_cpu_autograd():
	"""End-to-end gradient parity for the full Cherimoya model. CPU
	autograd uses pure PyTorch ops; CUDA autograd uses the Triton
	fwd+bwd kernels in every CheriBlock plus cuDNN/cuBLAS for the
	surrounding layers. The two must agree on every parameter grad and
	the input grad — this is the broadest regression guard for the
	training kernels.

	Tolerance budget: 3 stacked blocks, each with Triton conv+norm bwd
	feeding into cuBLAS linear bwd (TF32). Errors compound; allow
	~5e-3 absolute or relative. This is the realistic precision floor
	of fp32-with-TF32 training on GPU vs a fp32 CPU reference.

	The first GPU call to each block shape triggers Triton autotune. Its
	benchmark trials used to corrupt the backward's scratch buffer, so
	the first backward at a new shape came back wrong; the kernel now
	declares `restore_value` and that is fixed, with
	`tests/test_cheri_autotune.py` pinning it. The warmup below is kept
	anyway: it takes autotune's variable cost out of the measurement,
	which is worth having in a tolerance-bounded comparison."""

	torch.manual_seed(0)
	cpu_model = Cherimoya(n_filters=16, n_layers=3, signal_groups=[1],
		n_control_tracks=0, verbose=False)
	gpu_model = Cherimoya(n_filters=16, n_layers=3, signal_groups=[1],
		n_control_tracks=0, verbose=False).cuda()
	gpu_model.load_state_dict(cpu_model.state_dict())

	L = _input_window_for(cpu_model)

	with torch.enable_grad():
		xw = torch.randn(1, 4, L, device='cuda', requires_grad=True)
		yp, yc = gpu_model(xw)
		(yp.sum() + yc.sum()).backward()
		gpu_model.zero_grad()

	x_cpu = torch.randn(1, 4, L, requires_grad=True)
	x_gpu = x_cpu.detach().cuda().requires_grad_(True)

	y_prof_cpu, y_count_cpu = cpu_model(x_cpu)
	y_prof_gpu, y_count_gpu = gpu_model(x_gpu)

	(y_prof_cpu.sum() + y_count_cpu.sum()).backward()
	(y_prof_gpu.sum() + y_count_gpu.sum()).backward()

	assert torch.allclose(y_prof_cpu, y_prof_gpu.cpu(),
		atol=5e-3, rtol=5e-3), "forward profile diverged"
	assert torch.allclose(y_count_cpu, y_count_gpu.cpu(),
		atol=5e-3, rtol=5e-3), "forward counts diverged"

	cpu_params = dict(cpu_model.named_parameters())
	for name, gpu_p in gpu_model.named_parameters():
		cpu_p = cpu_params[name]
		if cpu_p.grad is None:
			assert gpu_p.grad is None, \
				f"{name}: CPU grad None but GPU grad is not"
			continue
		diff = (cpu_p.grad - gpu_p.grad.cpu()).abs().max().item()
		scale = max(cpu_p.grad.abs().max().item(), 1e-6)
		rel = diff / scale
		assert diff < 5e-3 or rel < 5e-3, \
			f"{name}: max-abs-diff={diff:.3e}  max-rel={rel:.3e}"

	in_diff = (x_cpu.grad - x_gpu.grad.cpu()).abs().max().item()
	assert in_diff < 5e-3, f"input grad max-abs-diff={in_diff:.3e}"


@pytest.mark.cuda
@pytest.mark.triton
def test_cherimoya_inference_megakernel_matches_cpu():
	"""End-to-end forward parity between the pure-PyTorch CPU model and
	the CUDA model under no_grad (which routes every CheriBlock through
	the new megakernel). bf16-dot precision accumulates across the
	stack of blocks, so the tolerance budget is looser than the
	single-block test but still pins a hard upper bound."""

	torch.manual_seed(0)
	cpu_model = Cherimoya(n_filters=16, n_layers=3, signal_groups=[1],
		n_control_tracks=0, verbose=False).eval()
	gpu_model = Cherimoya(n_filters=16, n_layers=3, signal_groups=[1],
		n_control_tracks=0, verbose=False).cuda().eval()
	gpu_model.load_state_dict(cpu_model.state_dict())

	L = _input_window_for(cpu_model)
	x = torch.randn(1, 4, L)

	with torch.no_grad():
		y_prof_cpu, y_count_cpu = cpu_model(x)
		y_prof_gpu, y_count_gpu = gpu_model(x.cuda())

	prof_diff = (y_prof_cpu - y_prof_gpu.cpu()).abs().max().item()
	count_diff = (y_count_cpu - y_count_gpu.cpu()).abs().max().item()
	assert prof_diff <= 5e-2, \
		f"CPU vs CUDA-megakernel profile max-abs-diff={prof_diff:.3e}"
	assert count_diff <= 5e-2, \
		f"CPU vs CUDA-megakernel counts max-abs-diff={count_diff:.3e}"


@pytest.mark.cuda
@pytest.mark.triton
def test_model_no_grad_stable_across_repeated_calls_cuda():
	"""A weight cache keyed only on Parameter identity could silently
	stale-hit if the model is reused across many inference passes
	(e.g., in saturation mutagenesis loops). Verify deterministic output
	across repeated no_grad forwards on the same input."""

	model = Cherimoya(n_filters=32, n_layers=2, verbose=False).cuda().eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L, device='cuda')

	with torch.no_grad():
		p1, c1 = model(X)
		p2, c2 = model(X)
		p3, c3 = model(X.clone())

	assert torch.equal(p1, p2)
	assert torch.equal(c1, c2)
	assert torch.equal(p1, p3)
	assert torch.equal(c1, c3)


# --------- control-track term in the count head ---------------------------

def test_counts_head_control_term_is_log_of_summed_controls():
	"""The count head takes ``log(sum(controls) + 1)`` as one extra input.

	Asserted on the arithmetic rather than by hooking a module, so it holds
	however that log happens to be spelled. The count path takes control
	tracks *only* through this term -- the trunk features come from the
	sequence alone -- so holding the sequence fixed and changing only the
	controls isolates it: the whole change in the prediction has to be the
	last column of the head's weight times the change in the log term."""

	torch.manual_seed(0)
	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1],
		n_control_tracks=2, verbose=False).eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L)

	ctl_a = torch.rand(1, 2, L)
	ctl_b = torch.rand(1, 2, L) * 7.0

	with torch.no_grad():
		_, counts_a = model(X, ctl_a)
		_, counts_b = model(X, ctl_b)

	start, end = model.trimming, L - model.trimming
	sums = [c[:, :, start:end].float().sum() for c in (ctl_a, ctl_b)]
	delta_term = torch.log(sums[1] + 1) - torch.log(sums[0] + 1)

	expected = model.linear.weight[:, -1] * delta_term
	observed = (counts_b - counts_a)[0]

	assert torch.allclose(observed, expected, atol=1e-5), (
		"count head's control term is not log(sum + 1): "
		"expected {}, got {}".format(expected.tolist(), observed.tolist()))


def test_counts_head_ignores_controls_outside_the_trimmed_window():
	"""Signal in the untrimmed flanks must not reach the count head, which
	is what makes the sum above a sum over ``[trimming, L - trimming)``."""

	torch.manual_seed(0)
	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1],
		n_control_tracks=2, verbose=False).eval()
	L = _input_window_for(model)
	X = torch.randn(1, 4, L)

	ctl = torch.zeros(1, 2, L)
	ctl[:, :, model.trimming:L - model.trimming] = 0.5

	flanked = ctl.clone()
	flanked[:, :, :model.trimming] = 99.0

	with torch.no_grad():
		_, counts = model(X, ctl)
		_, counts_flanked = model(X, flanked)

	assert torch.equal(counts, counts_flanked)


# --------- random_state initialization -------------------------------------

def _init_state(**kwargs):
	"""Build a small model and return its state dict."""

	params = dict(n_filters=8, n_layers=2, verbose=False)
	params.update(kwargs)
	return Cherimoya(**params).state_dict()


def test_random_state_reproduces_the_initialization():
	a = _init_state(random_state=0)
	b = _init_state(random_state=0)

	assert a.keys() == b.keys()
	for key in a:
		assert torch.equal(a[key], b[key]), (
			"parameter {} differs between two models built with the same "
			"random_state".format(key))


def test_random_state_reproduces_the_initialization_with_controls():
	"""The control path widens fconv and adds a column to the count head,
	so it is initialized by the same calls but at different shapes."""

	a = _init_state(random_state=0, n_control_tracks=2)
	b = _init_state(random_state=0, n_control_tracks=2)

	for key in a:
		assert torch.equal(a[key], b[key])


def test_random_state_ignores_the_global_rng():
	"""A seeded model must not depend on whatever the caller last seeded
	the global RNG with — that is the whole point of the local generator."""

	torch.manual_seed(999)
	a = _init_state(random_state=0)

	torch.manual_seed(111)
	b = _init_state(random_state=0)

	for key in a:
		assert torch.equal(a[key], b[key])


def test_different_random_state_changes_the_initialization():
	a = _init_state(random_state=0)
	b = _init_state(random_state=1)

	assert not torch.equal(a['iconv.weight'], b['iconv.weight'])


def test_no_random_state_leaves_the_initialization_unseeded():
	"""The default stays non-deterministic, so nothing that relied on
	fresh weights per construction changes."""

	a = _init_state()
	b = _init_state()

	assert not torch.equal(a['iconv.weight'], b['iconv.weight'])


def test_random_state_is_not_part_of_the_checkpoint_config():
	"""random_state describes how a model was initialized, not its
	architecture. Persisting it would put a key in the saved config that
	older versions would reject as an unexpected kwarg."""

	model = Cherimoya(n_filters=8, n_layers=2, verbose=False, random_state=0)
	assert 'random_state' not in model._init_kwargs()


def test_random_state_survives_a_save_load_round_trip(tmp_path):
	"""Loading restores weights from the state dict, so the loaded model
	matches the seeded one even though the seed itself is not stored."""

	model = Cherimoya(n_filters=8, n_layers=2, verbose=False, random_state=0)

	path = str(tmp_path / "seeded.torch")
	model.save(path)
	loaded = Cherimoya.load(path)

	a, b = model.state_dict(), loaded.state_dict()
	for key in a:
		assert torch.equal(a[key], b[key])


# --------- fixed loss weights ----------------------------------------------

def test_group_depths_sums_within_each_group():
	"""Each group's depth is a sum over its own channels only. With
	signal_groups=[1, 2] the first group is channel 0 and the second is
	channels 1-2, so a pooled sum would give both the same number."""

	from cherimoya.cherimoya import _group_depths

	y = torch.zeros(2, 3, 10)
	y[:, 0, :] = 1.0
	y[:, 1, :] = 2.0
	y[:, 2, :] = 3.0

	depths = _group_depths(y, [1, 2])
	assert depths.shape == (2,)
	assert torch.allclose(depths, torch.tensor([10.0, 50.0]))


def test_group_depths_averages_over_the_batch():
	"""The divisor is a batch mean, so two examples of different depth
	give their average rather than either one."""

	from cherimoya.cherimoya import _group_depths

	y = torch.zeros(2, 1, 4)
	y[0] = 1.0
	y[1] = 3.0

	assert torch.allclose(_group_depths(y, [1]), torch.tensor([8.0]))


def test_group_depths_is_floored_at_one():
	"""A group with no reads in a batch would otherwise divide by zero."""

	from cherimoya.cherimoya import _group_depths

	y = torch.zeros(2, 2, 5)
	y[:, 1, :] = 4.0

	depths = _group_depths(y, [1, 1])
	assert torch.allclose(depths, torch.tensor([1.0, 20.0]))


def test_group_depths_differs_from_a_pooled_mean():
	"""The point of the per-group form: a pooled divisor rescales every
	group by the same number and so leaves their weights relative to each
	other untouched."""

	from cherimoya.cherimoya import _group_depths

	y = torch.zeros(1, 2, 10)
	y[:, 0, :] = 1.0
	y[:, 1, :] = 9.0

	depths = _group_depths(y, [1, 1])
	pooled = y.sum(dim=(1, 2)).float().mean()

	assert not torch.allclose(depths, pooled.expand(2))
	assert torch.allclose(depths.sum(), pooled)


def test_group_depths_averaged_over_equal_shards_match_the_full_batch():
	"""Under DDP each device sees a quarter of the batch. Averaging the four
	devices' depths before the floor at 1, which is what `reduce` is for,
	must give the depths of the whole batch -- what the fixed loss weights
	divide by on one device."""

	from cherimoya.cherimoya import _group_depths

	g = torch.Generator().manual_seed(0)
	y = torch.randint(0, 6, (16, 3, 20), generator=g).float()
	y[:4, 0] = 0
	groups = [1, 2]

	per_shard = []
	for shard in y.chunk(4):
		_group_depths(shard, groups, reduce=lambda d: per_shard.append(d) or d)
	mean = torch.stack(per_shard).mean(dim=0)

	sharded = _group_depths(y.chunk(4)[0], groups, reduce=lambda d: mean)
	assert torch.allclose(sharded, _group_depths(y, groups))

	floored_first = torch.stack([d.clamp(min=1.0) for d in per_shard]).mean(0)
	assert not torch.allclose(floored_first, _group_depths(y, groups))


def test_group_depths_without_a_reduction_is_unchanged():
	from cherimoya.cherimoya import _group_depths

	g = torch.Generator().manual_seed(1)
	y = torch.randint(0, 6, (8, 3, 20), generator=g).float()
	assert torch.equal(_group_depths(y, [1, 2], reduce=None),
		_group_depths(y, [1, 2]))


def test_importing_cherimoya_turns_on_cudnn_benchmark():
	"""`import cherimoya` has always left `torch.backends.cudnn.benchmark`
	on. CUDA convolutions choose their kernels by it, so code that predicts
	after importing cherimoya gets different numbers without it. Checked in
	a fresh interpreter, since this test process has imported everything
	already."""

	import subprocess
	import sys

	code = ("import torch; assert not torch.backends.cudnn.benchmark; "
		"import cherimoya; print(torch.backends.cudnn.benchmark)")
	out = subprocess.run([sys.executable, "-c", code], capture_output=True,
		text=True, check=True).stdout.strip()
	assert out == "True"


def test_load_and_eval_inside_inference_mode(tmp_path):
	"""Weights created under `torch.inference_mode()` have no version
	counter, which the eval cache reads."""

	model = Cherimoya(n_filters=16, n_layers=2, compile=False, verbose=False,
		random_state=0)
	model.save(str(tmp_path / "m.torch"))
	X = torch.nn.functional.one_hot(torch.randint(0, 4,
		(2, 2 * model.trimming + 32)), 4).permute(0, 2, 1).float()

	with torch.inference_mode():
		loaded = Cherimoya.load(str(tmp_path / "m.torch"), compile=False).eval()
		y_profile, y_counts = loaded(X)

	with torch.no_grad():
		expected = model.eval()(X)
	assert torch.allclose(y_counts, expected[1], atol=1e-6)


@pytest.mark.parametrize("trimming", [0, 37, 38, 60])
@pytest.mark.parametrize("n_control_tracks", [0, 2])
@pytest.mark.parametrize("signal_groups", [[1, 2], [1] * 16])
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda",
	marks=pytest.mark.cuda)])
def test_profile_convolution_only_covers_what_the_output_reads(trimming,
	n_control_tracks, signal_groups, device, training):
	"""In training on a GPU the profile convolution runs over the output window
	and the 37 positions on each side of it, or up to the ends of the
	sequence, and otherwise over every position. The profile and its gradients
	are those of convolving every position."""

	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=signal_groups,
		n_control_tracks=n_control_tracks, trimming=trimming, compile=False,
		random_state=0).double().to(device)
	model.train(training)

	g = torch.Generator().manual_seed(0)
	L = 160
	X = torch.randn(3, 4, L, generator=g, dtype=torch.float64).to(device)
	X_ctl = (torch.rand(3, n_control_tracks, L, generator=g,
		dtype=torch.float64).to(device) if n_control_tracks else None)

	lengths, results = [], []
	hook = model.fconv.register_forward_pre_hook(
		lambda module, args: lengths.append(args[0].shape[-1]))
	start, end = trimming, L - trimming

	for whole in (False, True):
		x = X.clone().requires_grad_()
		if whole:
			h = model.igelu(model.iconv(x)).transpose(1, 2)
			for block in model.blocks:
				h = block(h)
			h = h.transpose(1, 2)
			if X_ctl is not None:
				h = torch.cat([h, X_ctl], dim=1)
			y = model.fconv(h)[:, :, start:end]
		else:
			# The count head averages in float32, so it stays in float32.
			model.linear.float()
			y = model(x, X_ctl)[0]
		model.zero_grad()
		(y ** 2).sum().backward()
		results.append((y.detach(), x.grad, model.fconv.weight.grad.clone(),
			model.iconv.weight.grad.clone()))
	hook.remove()

	read = min(end + 37, L) - max(start - 37, 0)
	cropped = training and device == "cuda"
	assert lengths == [read if cropped else L, L]
	for value, expected in zip(*results):
		assert value.shape == expected.shape
		assert torch.allclose(value, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("head", [
	lambda: torch.nn.Conv1d(8, 16, 75, padding=74, dilation=2),
	lambda: torch.nn.Conv1d(8, 16, 75, padding=60),
	lambda: torch.nn.Conv1d(8, 16, 75),
	lambda: torch.nn.Sequential(torch.nn.Conv1d(8, 8, 21, padding=10),
		torch.nn.Conv1d(8, 16, 75, padding=37)),
], ids=["dilated", "wide padding", "no padding", "two layers"])
def test_a_replaced_profile_head_trains_on_the_whole_sequence_cuda(head):
	"""The profile and gradients are those of evaluation mode, which always
	convolves every position."""

	torch.manual_seed(0)
	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1] * 16,
		trimming=60, compile=False, random_state=0)
	model.fconv = head()
	model.double().cuda()
	model.linear.float()
	X = torch.randn(3, 4, 300, dtype=torch.float64).cuda()

	results = []
	for training in (True, False):
		model.train(training).zero_grad()
		y = model(X)[0]
		(y ** 2).sum().backward()
		results.append([y.detach()] + [w.grad.clone() for w in
			[model.iconv.weight, *model.fconv.parameters()]])

	for value, expected in zip(*results):
		assert value.shape == expected.shape
		assert torch.allclose(value, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_pass_without_gradients_convolves_every_position_cuda():
	"""A loaded model is in training mode until ``eval()`` is called, and its
	predictions are the same either way."""

	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1] * 16,
		trimming=60, compile=False, random_state=0).cuda()
	lengths = []
	model.fconv.register_forward_pre_hook(
		lambda module, args: lengths.append(args[0].shape[-1]))

	with torch.no_grad():
		model.train()(torch.randn(3, 4, 300).cuda())
	assert lengths == [300]


def test_importing_the_package_makes_its_io_module_available():
	"""In its own process, as other tests import `cherimoya.io` themselves."""

	import subprocess
	import sys

	subprocess.run([sys.executable, "-c",
		"import cherimoya; cherimoya.io.normalize_signal_groups"], check=True)
