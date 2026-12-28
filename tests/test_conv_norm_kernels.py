"""The fixed-warp training kernels return the bits of the autotuned ones.

The order in which a kernel adds up a sum depends on `num_warps`, which the
kernels in `cheri.py` choose by timing. They are run here at the `num_warps`
the fixed-warp kernels use, which are among the ones autotuning picks from.
"""

import os
import subprocess
import sys

import pytest
import torch

from cherimoya import cheri


pytestmark = [pytest.mark.cuda, pytest.mark.triton]


def _skip_without_the_kernels(x, w):
	if not cheri._conv_norm_kernels.supports(x, w):
		pytest.skip("the kernels do not run under this version of Triton")


# Prints the number of graphs and of graph breaks.
TRACE_MODEL = """
import torch

from cherimoya import Cherimoya
from torch._dynamo.utils import counters

model = Cherimoya(n_filters=128, n_layers=9, signal_groups=[1], compile=False,
	verbose=False).cuda()
X = torch.randn(2, 4, 2114, device="cuda")

torch.compile(model._forward_impl, backend="eager")(X)
print(counters["stats"]["unique_graphs"], sum(counters["graph_break"].values()))
"""


class _Pinned:
	"""An autotuned kernel that always launches with one `num_warps`."""

	def __init__(self, kernel, num_warps):
		self.kernel = kernel.fn
		self.num_warps = num_warps

	def __getitem__(self, grid):
		def launch(*args, **kwargs):
			return self.kernel[grid](*args, num_warps=self.num_warps, **kwargs)

		return launch


def _inputs(N, L, C, dtype):
	generator = torch.Generator("cuda").manual_seed(0)
	x = torch.randn(N, L, C, device="cuda", generator=generator).to(dtype)
	w = torch.randn(3, C, device="cuda", generator=generator) * 0.3
	dy = torch.randn(N, L, C, device="cuda", generator=generator).to(dtype)
	return x, w, dy


def _run(x, w, dy, dilation):
	"""The output, dx and dw of the op."""

	x = x.clone().requires_grad_()
	w = w.clone().requires_grad_()
	y = cheri.FusedDilatedConvNormFunc.apply(x, w, dilation)
	y.backward(dy)
	return y.detach(), x.grad, w.grad


def _run_autotuned(monkeypatch, x, w, dy, dilation):
	kernels = cheri._conv_norm_kernels
	_, (forward, sums, gradient), _ = kernels._plan(x)

	with monkeypatch.context() as patch:
		patch.setattr(kernels, "supports", lambda x, w: False)
		for name, num_warps in (("_fwd_stats_kernel", forward),
			("_bwd_stats_kernel", sums), ("_bwd_apply_kernel", gradient),
			("_bwd_dx_kernel", 8)):
			patch.setattr(cheri, name, _Pinned(getattr(cheri, name), num_warps))

		return _run(x, w, dy, dilation)


@pytest.mark.parametrize("N,L,C,dtype", [
	(4, 2114, 64, torch.float32),
	(4, 2114, 128, torch.float32),
	(4, 2114, 256, torch.float32),
	(3, 40, 48, torch.bfloat16),
	(4, 2114, 128, torch.bfloat16),
	(4, 2114, 256, torch.bfloat16),
	(2, 1000, 72, torch.float16),
	(2, 1000, 200, torch.float32),
])
def test_bits_match_the_autotuned_kernels(monkeypatch, N, L, C, dtype):
	kernels = cheri._conv_norm_kernels
	x, w, dy = _inputs(N, L, C, dtype)
	_skip_without_the_kernels(x, w)

	for dilation in 1, 3, 32, 256:
		expected = _run_autotuned(monkeypatch, x, w, dy, dilation)

		for h200 in False, True:
			monkeypatch.setattr(kernels, "_is_h200", lambda index: h200)
			got = _run(x, w, dy, dilation)

			for name, a, b in zip(("y", "dx", "dw"), expected, got):
				assert a.dtype == b.dtype
				assert torch.equal(a, b), \
					"{} differs at dilation {}".format(name, dilation)


def test_x_is_not_modified():
	"""The kernels that add up the sums contain a store that must never run."""

	x, w, dy = _inputs(4, 2114, 128, torch.float32)
	x0, w0, dy0 = x.clone(), w.clone(), dy.clone()
	x.requires_grad_()
	w.requires_grad_()
	cheri.FusedDilatedConvNormFunc.apply(x, w, 4).backward(dy)

	assert torch.equal(x, x0)
	assert torch.equal(w, w0)
	assert torch.equal(dy, dy0)


@pytest.mark.parametrize("N,L,C", [(2, 1000, 32), (2, 1000, 100), (3, 65, 72)])
def test_other_shapes_use_the_autotuned_kernels(N, L, C):
	x, w, dy = _inputs(N, L, C, torch.float32)
	assert not cheri._conv_norm_kernels.supports(x, w)

	got = _run(x, w, dy, 2)

	x = x.cpu().requires_grad_()
	w = w.cpu().requires_grad_()
	y = cheri._cheri_conv_norm_cpu(x, w, 2)
	y.backward(dy.cpu())

	for a, b in zip((y.detach(), x.grad, w.grad), got):
		assert (a - b.cpu()).abs().max() < 1e-3 * a.abs().max()


def test_a_model_traces_as_one_graph():
	"""A graph break in the op makes torch.compile compile each block apart and
	then give up on them, which costs more time than the kernels save.

	Compiling is disabled in this process, so the model is traced in another."""

	env = {k: v for k, v in os.environ.items()
		if k not in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE")}
	root = os.path.dirname(os.path.dirname(cheri.__file__))
	env["PYTHONPATH"] = os.pathsep.join([root, env.get("PYTHONPATH", "")])

	result = subprocess.run([sys.executable, "-c", TRACE_MODEL], env=env,
		capture_output=True, text=True)

	assert result.returncode == 0, result.stderr
	assert result.stdout.split()[-2:] == ["1", "0"]
