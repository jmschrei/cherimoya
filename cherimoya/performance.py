# performance.py
# Authors: Alex Tseng <amtseng@stanford.edu>
#          Jacob Schreiber <jmschreiber91@gmail.com>

"""
Performance measures that evaluate a model but are not losses it is trained
with. A function whose arguments are `logps` and `true_counts` takes the
predictions in log space and the observed signal in counts.
"""

import torch

from ._utils import _signed_view
from ._utils import _sum_counts
from ._utils import _to_float
from ._utils import _validate_signal_groups
from .losses import MNLLLoss
from .losses import _pool_groups


def smooth_gaussian1d(x, kernel_sigma, kernel_width):
	"""Smooth a signal along the sequence length axis with a Gaussian kernel.

	Each sequence, and each channel within it, is smoothed independently.

	Parameters
	----------
	x: torch.tensor, shape=(n_sequences, n_channels, seq_len)
		A tensor to smooth along the last axis.

	kernel_sigma: float
		The standard deviation of the Gaussian to be applied.

	kernel_width: int
		The width of the kernel to be applied.


	Returns
	-------
	x_smooth: torch.tensor, shape=(n_sequences, n_channels, seq_len)
		The smoothed tensor.
	"""

	meshgrid = torch.arange(kernel_width, dtype=torch.float32,
		device=x.device)

	mean = (kernel_width - 1.) / 2.
	kernel = torch.exp(-0.5 * ((meshgrid - mean) / kernel_sigma) ** 2.0)
	kernel = kernel / torch.sum(kernel)
	kernel = kernel.reshape(1, 1, kernel_width).repeat(x.shape[1], 1, 1)
	return torch.nn.functional.conv1d(x, weight=kernel, groups=x.shape[1], 
		padding='same')


def batched_smoothed_function(logps, true_counts, f, smooth_predictions=False, 
	smooth_true=False, kernel_sigma=7, kernel_width=81, 
	exponentiate_logps=False, batch_size=200):
	"""Apply a function to predicted and true values in batches, smoothing
	either of them first if asked.


	Parameters
	----------
	logps: torch.tensor
		The predicted log probabilities.

	true_counts: torch.tensor
		The true values, usually integer counts.

	f: function
		The function to apply, which returns one value per example and channel.

	smooth_predictions: bool, optional
		Whether to apply a Gaussian filter to the predictions. Default is 
		False.

	smooth_true: bool, optional
		Whether to apply a Gaussian filter to the true values. Default is
		False.

	kernel_sigma: float, optional
		The standard deviation of the Gaussian to be applied. Default is 7.

	kernel_width: int, optional
		The width of the kernel to be applied. Default is 81.

	exponentiate_logps: bool, optional
		Whether to exponentiate each batch of log probabilities. Default is
		False.

	batch_size: int, optional
		The number of examples in each batch to evaluate at a time. Default
		is 200.


	Returns
	-------
	results: torch.tensor, shape=(n, n_channels)
		The values the function returned.
	"""

	n = logps.shape[0]
	results = torch.empty(*logps.shape[:2])

	for start in range(0, n, batch_size):
		end = start + batch_size

		logps_ = logps[start:end]
		true_counts_ = _to_float(true_counts[start:end])

		if smooth_predictions:
			logps_ = torch.exp(logps_)
			logps_ = smooth_gaussian1d(logps_, kernel_sigma, kernel_width)

			if exponentiate_logps == False:
				logps_ = torch.log(logps_)
		else:
			if exponentiate_logps:
				logps_ = torch.exp(logps_)

		if smooth_true:
			true_counts_ = smooth_gaussian1d(true_counts_, kernel_sigma, kernel_width)

		results[start:end] = f(logps_, true_counts_) 

	return results


def _kl_divergence(probs1, probs2):
	"""KL(probs1 || probs2) across the last axis, of probabilities that are not
	renormalized. A position where either is 0 contributes 0."""

	idxs = ((probs1 != 0) & (probs2 != 0))
	quot_ = torch.divide(probs1, probs2)

	quot = torch.ones_like(probs1)
	quot[idxs] = quot_[idxs]
	return torch.sum(probs1 * torch.log(quot), dim=-1)


def jensen_shannon_distance(logps, true_counts):
	"""The Jensen-Shannon divergence between two tensors across the last axis.

	Despite the name, no square root is taken, so this is the divergence rather
	than the distance. Both tensors are normalized to sum to 1 across the last
	axis; where the counts sum to 0, the result is NaN.


	Parameters
	----------
	logps: torch.Tensor
		Log probabilities or logits.

	true_counts: torch.Tensor, shape=logps.shape
		The observed counts at each position.


	Returns
	-------
	jsd: torch.Tensor, shape=logps.shape[:-1]
		The Jensen-Shannon divergence of each element.
	"""

	probs1 = torch.exp(logps)
	probs1_sum = torch.sum(probs1, dim=-1, keepdims=True)
	probs1 = torch.divide(probs1, probs1_sum, out=torch.zeros_like(probs1))

	probs2_sum = torch.sum(true_counts, dim=-1, keepdims=True)
	probs2 = torch.divide(true_counts, probs2_sum, out=torch.zeros_like(true_counts))
	probs2 = probs2.type(probs1.dtype)

	mid = 0.5 * (probs1 + probs2)
	return 0.5 * (_kl_divergence(probs1, mid) + _kl_divergence(probs2, mid))


def pearson_corr(arr1, arr2):
	"""The Pearson correlation between two tensors across the last axis.

	The correlation is 0 where either tensor is constant.


	Parameters
	----------
	arr1: torch.Tensor
		One of the tensors to correlate.

	arr2: torch.Tensor, shape=arr1.shape
		The other tensor to correlate.


	Returns
	-------
	correlation: torch.Tensor, shape=arr1.shape[:-1]
		The correlation of each element.
	"""

	mean1 = torch.mean(arr1, axis=-1).unsqueeze(-1)
	mean2 = torch.mean(arr2, axis=-1).unsqueeze(-1)
	dev1, dev2 = arr1 - mean1, arr2 - mean2

	sqdev1, sqdev2 = torch.square(dev1), torch.square(dev2)
	numer = torch.sum(dev1 * dev2, axis=-1)
	var1, var2 = torch.sum(sqdev1, axis=-1), torch.sum(sqdev2, axis=-1)  # Variances
	denom = torch.sqrt(var1 * var2)

	correlation = torch.zeros_like(numer)
	correlation[denom != 0] = numer[denom != 0] / denom[denom != 0]
	return correlation


def spearman_corr(arr1, arr2):
	"""The Spearman correlation between two tensors across the last axis.

	Ties are broken by position in the tensor rather than given a shared rank,
	so the result is not the usual Spearman correlation for heavily tied input.


	Parameters
	----------
	arr1: torch.Tensor
		One of the tensors to correlate.

	arr2: torch.Tensor, shape=arr1.shape
		The other tensor to correlate.


	Returns
	-------
	correlation: torch.Tensor, shape=arr1.shape[:-1]
		The correlation of each element.
	"""

	ranks1 = arr1.argsort().argsort().type(torch.float32)
	ranks2 = arr2.argsort().argsort().type(torch.float32)
	return pearson_corr(ranks1, ranks2)


def mean_squared_error(arr1, arr2):
	"""The mean squared error between two tensors across the last axis.


	Parameters
	----------
	arr1: torch.Tensor
		A tensor of values.

	arr2: torch.Tensor, shape=arr1.shape
		Another tensor of values.


	Returns
	-------
	mse: torch.Tensor, shape=arr1.shape[:-1]
		The mean squared error of each element.
	"""

	return torch.mean(torch.square(arr1 - arr2), axis=-1)


def calculate_performance_measures(logps, true_counts, pred_log_counts,
	labels=None, kernel_sigma=7, kernel_width=81, smooth_true=False,
	smooth_predictions=False, measures=None, signal_groups=None):
	"""Calculate a set of performance measures from predicted and observed data.

	The profile measures compare the observed and predicted profile of each
	example and channel:

	- ``profile_mnll``: the multinomial negative log-likelihood of the observed
	  profile.
	- ``profile_jsd``: the Jensen-Shannon divergence.
	- ``profile_pearson``: the Pearson correlation.
	- ``profile_spearman``: the Spearman correlation.

	The count measures compare the observed and predicted log counts across
	examples:

	- ``count_pearson``: the Pearson correlation.
	- ``count_spearman``: the Spearman correlation.
	- ``count_mse``: the mean squared error.

	The observed profile, which is sparse at basepair resolution, can be smoothed
	with a Gaussian before the profile correlations and divergence are taken.


	Parameters
	----------
	logps: torch.Tensor, shape=(n, n_strands, length)
		The predicted logits or log probabilities of each channel.

	true_counts: torch.Tensor, shape=(n, n_strands, length)
		The observed counts at each position, in any dtype. A dtype other than
		float32 or float64 is converted to float32 a batch at a time.

	pred_log_counts: torch.Tensor, shape=(n, n_outputs)
		The predicted log counts of each example.

	labels: torch.Tensor, shape=(n,) or None, optional
		Whether each example is a peak (1) or a background locus (0). If given,
		each measure is also computed on the peaks alone and returned under a
		``within_peak_`` prefix, and ``auprc`` and ``auroc`` for separating the
		two classes are added. Those two score the first count output only, so
		for a model with several groups they describe the first. Default is
		None.

	kernel_sigma: int, optional
		The standard deviation of the Gaussian. Default is 7.

	kernel_width: int, optional
		The width of the Gaussian kernel. Default is 81.

	smooth_true: bool, optional
		Whether to smooth the observed profile, for every profile measure but
		``profile_mnll``. Default is False.

	smooth_predictions: bool, optional
		Whether to smooth the predicted profile. Default is False.

	measures: None or list, optional
		The names of the measures to calculate. If None, calculate all of them.
		Default is None.

	signal_groups: list of int or None, optional
		The number of channels in each signal group. If given, the observed
		counts are summed within each group, as the count head predicts them. If
		None, they are summed over every channel, and each predicted count is
		compared with that total. Default is None.


	Returns
	-------
	measures_: dict of torch.Tensors
		The measures by name. A profile measure has shape (n, n_strands) and a
		count measure (n_outputs,); ``auprc`` and ``auroc`` are floats.
	"""

	from sklearn.metrics import average_precision_score
	from sklearn.metrics import roc_auc_score
	
	if labels is not None:
		in_peaks = labels == 1
		
		measures_ = calculate_performance_measures(
			logps[in_peaks],
			_signed_view(true_counts)[in_peaks].view(true_counts.dtype),
			pred_log_counts[in_peaks],
			kernel_sigma=kernel_sigma,
			kernel_width=kernel_width,
			smooth_true=smooth_true,
			smooth_predictions=smooth_predictions,
			measures=measures,
			signal_groups=signal_groups
		)

		measures_ = {
			"within_peak_" + key: value for key, value in measures_.items()
		}

		measures_['auprc'] = average_precision_score(labels, pred_log_counts[:, 0])
		measures_['auroc'] = roc_auc_score(labels, pred_log_counts[:, 0])
		
	else:
		measures_ = {}
	
	logps = torch.nn.functional.log_softmax(logps, dim=-1)

	if measures is None or 'profile_mnll' in measures: 
		measures_['profile_mnll'] = batched_smoothed_function(logps=logps, 
			true_counts=true_counts, f=MNLLLoss, 
			smooth_predictions=smooth_predictions, smooth_true=False, 
			kernel_sigma=kernel_sigma, kernel_width=kernel_width)

	if measures is None or 'profile_jsd' in measures: 
		measures_['profile_jsd'] = batched_smoothed_function(logps=logps, 
			true_counts=true_counts, f=jensen_shannon_distance, 
			smooth_predictions=smooth_predictions, smooth_true=smooth_true, 
			kernel_sigma=kernel_sigma, kernel_width=kernel_width)

	if measures is None or 'profile_pearson' in measures:
		measures_['profile_pearson'] = batched_smoothed_function(logps=logps, 
			true_counts=true_counts, f=pearson_corr, 
			smooth_predictions=smooth_predictions, smooth_true=smooth_true, 
			exponentiate_logps=True, kernel_sigma=kernel_sigma, 
			kernel_width=kernel_width)

	if measures is None or 'profile_spearman' in measures:
		measures_['profile_spearman'] = batched_smoothed_function(logps=logps, 
			true_counts=true_counts, f=spearman_corr, 
			smooth_predictions=smooth_predictions, smooth_true=smooth_true, 
			exponentiate_logps=True, kernel_sigma=kernel_sigma, 
			kernel_width=kernel_width)


	n_pred = pred_log_counts.shape[-1]
	per_channel = _sum_counts(true_counts, -1)

	if signal_groups is not None:
		# Any other grouping would score the predictions against wrong totals.
		_validate_signal_groups(signal_groups)
		if n_pred != len(signal_groups):
			raise ValueError("signal_groups has {} groups but pred_log_counts "
				"has {} count outputs.".format(len(signal_groups), n_pred))
		if sum(signal_groups) != per_channel.shape[-1]:
			raise ValueError(
				"sum(signal_groups)={} does not match true_counts channel "
				"count ({})".format(sum(signal_groups),
					per_channel.shape[-1]))
		per_target = _pool_groups(per_channel, signal_groups)
	else:
		per_target = per_channel.sum(dim=-1, keepdim=True)

	true_log_counts = torch.log(per_target + 1)

	if measures is None or 'count_pearson' in measures:
		measures_['count_pearson'] = pearson_corr(pred_log_counts.T,
			true_log_counts.T)

	if measures is None or 'count_spearman' in measures:
		measures_['count_spearman'] = spearman_corr(pred_log_counts.T,
			true_log_counts.T)

	if measures is None or 'count_mse' in measures:
		measures_['count_mse'] = mean_squared_error(pred_log_counts.T,
			true_log_counts.T)

	return measures_
