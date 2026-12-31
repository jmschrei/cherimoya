# _standard_model.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
Whether a model is made of the modules that `Cherimoya` builds.

The fast paths of `saturation_mutagenesis` and `variant_effect` read a model's
weights rather than call its modules, so they are only for a model that this
holds for.
"""

import torch

from .cheri import CheriBlock
from .cheri import FusedDilatedConvNorm
from .cheri import _has_hooks
from .cherimoya import Cherimoya
from .cherimoya import _is_same_padded


def _is_tanh_gelu(module):
	return type(module) is torch.nn.GELU and module.approximate == 'tanh'


def not_standard(model, profile=True):
	"""Why the weights do not tell what a model computes, or None if they do.

	Without `profile`, the profile head and the trimming are not looked at."""

	if type(model) is not Cherimoya:
		return "the model is not a Cherimoya"
	if len(model.blocks) == 0:
		return "the model has no blocks"
	if any(type(block) is not CheriBlock for block in model.blocks):
		return "a block is not a CheriBlock"
	if not all(type(block.conv) is FusedDilatedConvNorm
			and _is_tanh_gelu(block.activation)
			and type(block.linear1) is type(block.linear2) is torch.nn.Linear
			and block.linear1.bias is None and block.linear2.bias is None
			for block in model.blocks):
		return "a layer of a block was replaced"
	if not (_is_same_padded(model.iconv) and _is_tanh_gelu(model.igelu)
			and type(model.linear) is torch.nn.Linear
			and model.linear.bias is not None
			and (not profile or _is_same_padded(model.fconv))):
		return "the stem or a head was replaced"
	if profile and model.trimming < 0:
		return "the trimming is negative"
	if _has_hooks(model.modules()):
		return "a module has a hook"
	return None
