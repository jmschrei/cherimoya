# cherimoya_cli evaluate command
# Author: Jacob Schreiber <jmschreiber91@gmail.com>


# The most bytes of logits the measures are taken over at a time.
_CHUNK_BYTES = 2**28


def run(args):

	import os

	import torch

	from sklearn.metrics import average_precision_score
	from sklearn.metrics import roc_auc_score
	from tangermeme.io import _interleave_loci
	from tangermeme.io import extract_loci
	from tangermeme.predict import predict
	from tqdm import tqdm

	from cherimoya import Cherimoya
	from cherimoya import ControlWrapper
	from cherimoya.io import _open_signals
	from cherimoya.io import _resolve_dtype
	from cherimoya.io import _sum_counts
	from cherimoya.io import _to_float
	from cherimoya.io import channel_permutation_from_groups
	from cherimoya.io import normalize_signal_groups
	from cherimoya.performance import calculate_performance_measures
	from .._checks import check_device
	from .._checks import check_given
	from .._checks import check_loci
	from ..defaults import default_evaluate_parameters
	from ..utils import merge_parameters

	parameters = merge_parameters(args.parameters, default_evaluate_parameters)
	if parameters["skip"]:
		return

	check_given(parameters, "model")
	check_device(parameters["device"])
	check_loci(parameters["loci"], parameters["sequences"],
		summits=parameters["summits"], allow_empty=True)

	signal_files, signal_groups = normalize_signal_groups(parameters["signals"])
	control_files, control_groups = normalize_signal_groups(parameters["controls"])
	parameters["signals"] = _open_signals(signal_files)
	parameters["controls"] = _open_signals(control_files)
	signal_dtype = _resolve_dtype(parameters["signal_dtype"],
		parameters["signals"])
	control_dtype = _resolve_dtype(parameters["control_dtype"],
		parameters["controls"])

	measure_names = [
		"profile_mnll",
		"profile_jsd",
		"profile_pearson",
		"profile_spearman",
		"count_pearson",
		"count_spearman",
		"count_mse",
	]

	negative_measure_names = [
		"all_count_pearson",
		"all_count_spearman",
		"all_count_mse",
		"auroc",
		"auprc",
	]

	###

	model = Cherimoya.load(parameters["model"], device=parameters["device"],
		compile=parameters["compile"],
		compile_mode=parameters["compile_mode"])

	out_window = parameters["in_window"] - 2 * model.trimming
	if parameters["out_window"] != out_window:
		raise ValueError("This model predicts {} positions from an `in_window` of "
			"{}, but `out_window` is {}. Use the windows it was trained with."
			.format(max(out_window, 0), parameters["in_window"],
				parameters["out_window"]))

	# `extract_loci` raises when no locus falls on `chroms`, so that case
	# is checked first, for the loci here and for the negatives below.
	if len(_interleave_loci(parameters["loci"], parameters["chroms"])) == 0:
		fname = parameters["performance_filename"]
		print("No loci on chromosomes {}, so {} was not written.{}".format(
			parameters["chroms"], fname, " The file of that name is from an "
			"earlier run." if os.path.exists(fname) else ""))
		return

	examples = extract_loci(
		sequences=parameters["sequences"],
		signals=parameters["signals"],
		in_signals=parameters["controls"],
		loci=parameters["loci"],
		chroms=parameters["chroms"],
		in_window=parameters["in_window"],
		out_window=parameters["out_window"],
		exclusion_lists=parameters["exclusion_lists"],
		summits=parameters["summits"],
		max_jitter=0,
		ignore=list("QWERYUIOPSDFHJKLZXVBNM"),
		signal_dtype=signal_dtype,
		in_signal_dtype=control_dtype,
		verbose=parameters["verbose"],
	)

	# The signals of the peaks and the negatives are kept apart rather than
	# joined, which would hold them twice for a moment. Their inputs, which
	# do not grow with the number of tracks, are joined, so the model sees
	# the batches it did when the two were predicted together.
	y_parts = [examples[1]]
	X_parts = [examples[0]]
	X_ctl_parts = [examples[2]] if parameters["controls"] is not None else None
	del examples

	negatives = parameters.get("negatives")
	if negatives is not None and len(_interleave_loci(negatives,
		parameters["chroms"])) > 0:
		negatives = extract_loci(
			sequences=parameters["sequences"],
			signals=parameters["signals"],
			in_signals=parameters["controls"],
			loci=parameters["negatives"],
			chroms=parameters["chroms"],
			in_window=parameters["in_window"],
			out_window=parameters["out_window"],
			exclusion_lists=parameters["exclusion_lists"],
			max_jitter=0,
			ignore=list("QWERYUIOPSDFHJKLZXVBNM"),
			signal_dtype=signal_dtype,
			in_signal_dtype=control_dtype,
			verbose=parameters["verbose"],
		)
		X_parts.append(negatives[0])
		y_parts.append(negatives[1])
		if X_ctl_parts is not None:
			X_ctl_parts.append(negatives[2])
		del negatives

	n_peaks = len(y_parts[0])
	X = torch.cat(X_parts)
	X_ctl = None if X_ctl_parts is None else torch.cat(X_ctl_parts)
	del X_parts, X_ctl_parts

	if parameters["controls"] is None and model.n_control_tracks > 0:
		model = ControlWrapper(model)

	model_signal_groups = getattr(model, "signal_groups", None)
	if model_signal_groups is None:
		model_signal_groups = signal_groups

	if parameters["reverse_complement_average"]:
		# The reverse complement swaps the strands within each group but
		# keeps the groups in order, as it does in training.
		signal_perm = channel_permutation_from_groups(model.signal_groups)
		if X_ctl is not None:
			control_perm = channel_permutation_from_groups(control_groups)

	def _predict(X, X_ctl):
		y_hat_logits, y_hat_logcounts = predict(model, X,
			args=None if X_ctl is None else (X_ctl,),
			batch_size=parameters["batch_size"], device=parameters["device"],
			dtype=parameters["dtype"], verbose=False)

		if parameters["reverse_complement_average"]:
			X_ctl_rc = None
			if X_ctl is not None:
				X_ctl_rc = (X_ctl[:, control_perm].flip(-1),)

			y_hat_logits_rc, y_hat_logcounts_rc = predict(model,
				torch.flip(X, dims=(-1, -2)), args=X_ctl_rc,
				batch_size=parameters["batch_size"],
				device=parameters["device"], dtype=parameters["dtype"],
				verbose=False)

			y_hat_logits_rc = y_hat_logits_rc[:, signal_perm].flip(-1)
			y_hat_logits = (y_hat_logits + y_hat_logits_rc) / 2
			y_hat_logcounts = (y_hat_logcounts + y_hat_logcounts_rc) / 2

		return y_hat_logits, y_hat_logcounts

	# The loci are predicted a chunk at a time and only the measures of each
	# locus are kept, so neither the logits of the whole set nor the
	# measures' temporaries over it are ever held. A chunk is a whole number
	# of batches, so the model sees the batches it would over the whole set,
	# and the profile measures, which are computed locus by locus, are taken
	# over slices of at most `_CHUNK_BYTES` of logits. The negatives need
	# only their predicted counts.
	profile_names = [name for name in measure_names
		if name.startswith("profile_")]
	y_peaks = y_parts[0]
	n_channels = y_peaks.shape[1]
	row_bytes = n_channels * y_peaks.shape[-1] * 4
	batch_size = parameters["batch_size"]
	chunk = batch_size * max(1, _CHUNK_BYTES // (row_bytes * batch_size))
	step = max(1, _CHUNK_BYTES // row_bytes)

	observed = torch.cat([_sum_counts(y, -1) for y in y_parts])
	del y_parts

	profile = {name: [] for name in profile_names}
	y_hat_logcounts = []
	with tqdm(total=len(X), disable=not parameters["verbose"]) as progress:
		for start in range(0, len(X), chunk):
			end = start + chunk
			logits_, logcounts_ = _predict(X[start:end],
				None if X_ctl is None else _to_float(X_ctl[start:end]))

			for lo in range(start, min(end, n_peaks), step):
				hi = min(lo + step, end, n_peaks)
				values = calculate_performance_measures(
					logits_[lo-start:hi-start], y_peaks[lo:hi],
					logcounts_[lo-start:hi-start], measures=profile_names,
					signal_groups=model_signal_groups)
				for name in profile_names:
					profile[name].append(values[name])

			y_hat_logcounts.append(logcounts_)
			del logits_
			progress.update(len(logcounts_))

	del X, X_ctl, y_peaks
	y_hat_logcounts = torch.cat(y_hat_logcounts)

	# The count measures need every locus at once but only one total per
	# channel, which goes in as a profile of length one.
	count_names = ["count_pearson", "count_spearman", "count_mse"]

	def _count_measures(n):
		return calculate_performance_measures(
			torch.zeros(n, n_channels, 1), observed[:n].unsqueeze(-1),
			y_hat_logcounts[:n], measures=count_names,
			signal_groups=model_signal_groups)

	measures = {name: torch.cat(values) for name, values in profile.items()}
	measures.update(_count_measures(n_peaks))

	labels = (torch.arange(len(observed)) < n_peaks).numpy()
	has_negatives = len(observed) > n_peaks
	if has_negatives:
		all_measures = _count_measures(len(observed))

	groups = model_signal_groups or [n_channels]
	rows = []
	offset = 0
	for i, g in enumerate(groups):
		row = []
		for name in measure_names:
			value = measures[name]
			if name.startswith("profile_"):
				row.append(value[:, offset : offset + g].mean().item())
			else:
				row.append(value[i].item() if value.ndim >= 1 else value.item())

		if has_negatives:
			for name in ["count_pearson", "count_spearman", "count_mse"]:
				value = all_measures[name]
				row.append(value[i].item() if value.ndim >= 1 else value.item())
			scores = y_hat_logcounts[:, i].float().numpy()
			row.append(roc_auc_score(labels, scores))
			row.append(average_precision_score(labels, scores))
		else:
			row.extend([float("nan")] * len(negative_measure_names))

		rows.append(row)
		offset += g

	def _format_rows():
		yield "\t".join(measure_names + negative_measure_names)
		for row in rows:
			yield "\t".join(str(v) for v in row)

	with open(parameters["performance_filename"], "w") as outfile:
		outfile.write("\n".join(_format_rows()))

	if parameters["verbose"]:
		for line in _format_rows():
			print(line)
