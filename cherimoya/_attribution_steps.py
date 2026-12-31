# _attribution_steps.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
How the engines of `deep_lift_shap` and `pisa` run their work on a GPU:
compiled passes, and steps that are queued ahead and made smaller when memory
runs out.
"""

import functools
import gc
import inspect

import torch


RECOMPILE_LIMIT = 8
"""Compiles allowed per compiled pass of one engine, where torch.compile
takes `isolate_recompiles`. A pass compiles once per step size, which halves
each time memory runs out."""


class Rejected(Exception):
	"""Raised by the consumer of an engine's results to end the run."""

	def __init__(self, n_done):
		super().__init__(n_done)
		self.n_done = n_done


def compile_pass(fn):
	"""fn under torch.compile, as an engine runs its passes on CUDA.

	Dynamo stops compiling a function after `recompile_limit` compiles, 8 by
	default, and raises under fullgraph. Where torch.compile takes
	`isolate_recompiles` (torch 2.13 and later), the compiled fn has its own
	count. Before that, every compile of fn in the process counts towards
	one limit, so the limit is raised to Dynamo's
	`accumulated_recompile_limit` while fn runs, and engines of the same
	shapes share their compiled code.


	Parameters
	----------
	fn: callable
		The pass, a module-level function of tensors.


	Returns
	-------
	compiled: callable
		The compiled fn.
	"""

	kwargs = {"fullgraph": True, "dynamic": False, "mode": "default"}
	parameters = inspect.signature(torch.compile).parameters
	if {"recompile_limit", "isolate_recompiles"} <= set(parameters):
		return torch.compile(fn, recompile_limit=RECOMPILE_LIMIT,
			isolate_recompiles=True, **kwargs)

	compiled = torch.compile(fn, **kwargs)

	@functools.wraps(fn)
	def run(*args, **kwargs):
		config = torch._dynamo.config
		with config.patch(recompile_limit=config.accumulated_recompile_limit):
			return compiled(*args, **kwargs)

	return run


def dynamo_compiles():
	"""A count of Dynamo's work in this process, the frames handed to it
	(not counted under fullgraph) plus the graphs it compiled, which moves
	only when a compiled function traces; None when this torch does not
	keep it."""

	try:
		from torch._dynamo.utils import counters
		return int(counters["frames"]["total"]
			+ counters["stats"]["unique_graphs"])
	except Exception:
		return None


def available_memory(device):
	"""The bytes this process can use on a GPU: what is free plus what its
	caching allocator holds unused."""

	free, _ = torch.cuda.mem_get_info(device)
	return (free + torch.cuda.memory_reserved(device)
		- torch.cuda.memory_allocated(device))


def run_steps(n, size, prepare, step, consume, device, unit, logger):
	"""Run `step` over `n` sequences, halving `size` when memory runs out.

	On a GPU a step is queued before the host waits for the one before it.


	Parameters
	----------
	n: int
		The number of sequences.

	size: int
		What `prepare` and `step` size their work by.

	prepare: callable
		Given the first sequence of a step and `size`, the end of the step's
		sequences and its input on the host, in pinned memory for a GPU.

	step: callable
		Given that input on the device and `size`, a sequence of tensors.

	consume: callable
		Given the first sequence of a step, its end and the tensors on the
		host, stores them. It is called in order.

	device: torch.device
		The device.

	unit: str
		What `size` counts, for the log.

	logger: logging.Logger
		Where a smaller size is reported.
	"""

	cuda = device.type == "cuda"

	def finish(a, b, out, done):
		if done is not None:
			done.synchronize()

		consume(a, b, out)

	a, pending, compiles = 0, None, cuda
	while a < n:
		count = dynamo_compiles() if cuda else None
		b, rows = prepare(a, size)

		# The error is handled outside the except clause: its traceback holds
		# the failed step's tensors, which must be freed before the cache is
		# emptied.
		failed, done = None, None
		try:
			out = step(rows.to(device, non_blocking=True), size)
			if cuda:
				out = [t.to("cpu", non_blocking=True) for t in out]
				done = torch.cuda.Event(blocking=True)
				done.record()
		except torch.cuda.OutOfMemoryError as exc:
			if size == 1:
				raise

			failed = str(exc).strip().split("\n")[0]

		if failed is not None:
			if pending is not None:
				finish(*pending)
				pending = None

			torch.cuda.synchronize(device)
			gc.collect()
			torch.cuda.empty_cache()
			logger.warning("out of GPU memory with %d %s; retrying with %d "
				"(%s)", size, unit, size // 2, failed)
			size //= 2
			compiles = True
			continue

		# A call that compiles leaves Dynamo's tracing state in reference
		# cycles that hold a whole step's activations. Only the cyclic garbage
		# collector frees them. A full collection scans every object in the
		# process, so it runs only after a step that traced.
		traced = compiles if count is None else dynamo_compiles() != count
		if traced:
			gc.collect()

		compiles = False

		if pending is not None:
			finish(*pending)

		pending = (a, b, out, done)
		a = b

	if pending is not None:
		finish(*pending)
