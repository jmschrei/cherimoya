# cherimoya_cli defaults
# Author: Jacob Schreiber <jmschreiber91@gmail.com>
#
# A note on `signals` / `controls`:
#
# These accept either a flat list of file paths or a structured list
# whose entries are each ``str`` (a one-channel unstranded group) or
# ``list[str]`` (a multi-channel group such as a stranded ``(+, -)``
# pair). The grouping decides how reverse-complement augmentation
# permutes channels and how many predictions the count head emits.
# Examples::
#
#     "signals": ["atac.bw"]
#         # one unstranded group, one count prediction
#
#     "signals": [["ctcf.+.bw", "ctcf.-.bw"]]
#         # one stranded group, one count prediction shared across +/-
#
#     "signals": ["atac.bw", ["ctcf.+.bw", "ctcf.-.bw"]]
#         # one unstranded group + one stranded group; two count predictions
#
# A flat list of N files is now interpreted as N independent unstranded
# groups. BPNet-style callers that previously passed ``["plus.bw",
# "minus.bw"]`` as a stranded pair must update to the nested form
# ``[["plus.bw", "minus.bw"]]`` to keep the +/- swap on RC.

# A note on `training_loader` / `validation_data`:
#
# Each names a function that `fit` calls in place of its own data loading,
# as "package.module:attribute", or as {"target": ..., "kwargs": {...}} to
# bind keyword arguments. `training_loader` is called as
# `f(rank, world_size)` and returns the training loader for that device;
# `validation_data` is called with no arguments and returns
# `(X, y, X_ctl, labels)`, where `X_ctl` and `labels` may be null. Either
# may be set without the other, and the module must be importable where
# `fit` runs (on `PYTHONPATH`, or installed). `steps_per_epoch` is the
# number of batches the loader for one device yields in an epoch, from
# which the learning-rate schedules and `min_total_steps` are laid out;
# when it is null, `fit` calls `training_loader` as `f(0, 1)` and takes
# the length of what it returns, so the loader must then have a `len()`.
# Either way each device's loader must yield that many batches, which is
# checked when it has a length. `steps_per_epoch` is ignored without a
# `training_loader`. `batch_size`, `num_workers`, `max_jitter`,
# `negative_ratio`, `reverse_complement` and `training_chroms` do not
# reach a `training_loader`. `random_state` seeds the global random number
# generators before it is called, which reach its data only if it draws
# from them; bind what it needs in its kwargs, a seed included, so that
# every device draws the same examples. `sequences`, `loci` and
# `negatives` must still be present, as null if nothing else reads them.
# `signals` and `controls` still declare the tracks and their grouping,
# which is what the model is built from, and the controls `validation_data`
# returns must match them. The evaluation after training still reads the
# files they name; set `validation_chroms` and `test_chroms` to null to
# skip it.

# A note on `random_state`:
#
# Training is seeded by default so that a run can be repeated: the seed
# fixes the model's initialization and the peak/negative sampler's draw
# order. Set it to any other integer to get an independent run -- rerunning
# the same JSON unchanged reproduces the same model rather than giving an
# independent replicate. Setting it to null does not turn seeding off; it
# means "draw a seed, print it, and record it in the evaluate JSONs", so an
# unplanned run can still be repeated afterwards.
#
# Seeding does not make CUDA training bitwise reproducible. The fused
# conv+norm kernel reduces with relaxed atomics, so the summation order
# varies between launches, and two same-seed GPU runs diverge as training
# compounds that difference. What the seed fixes is the initialization and
# the sequence of examples, not the arithmetic. CPU runs with the same seed
# are bitwise identical.

# A note on `num_threads`:
#
# This is the number of threads PyTorch gives CPU operations in each
# process `fit` runs, one per device; PyTorch gives each DataLoader worker
# one whatever this is set to.
# A GPU fit does little CPU work in that process, loading the data and
# computing the validation measures each epoch. On a machine with many
# cores, PyTorch's default of one thread per physical core runs that work
# slower than a few threads do, and takes those cores from other jobs.
# Training on the CPU needs more: raise it, or set it to null to keep
# PyTorch's default.

training_chroms = ["chr2", "chr4", "chr5", "chr7", "chr9", "chr10", "chr11",
	"chr12", "chr13", "chr14", "chr15", "chr16", "chr17", "chr18", "chr19",
	"chr21", "chr22", "chrX", "chrY"]

validation_chroms = ['chr8', 'chr20']

# Held out of both lists above, and scored once after training to give a
# performance estimate that did not take part in choosing the checkpoint.
test_chroms = ['chr1', 'chr3', 'chr6']


default_detect_shift_parameters = {
	'assay': 'atac',
	'chrom': None,
	'max_reads': 2000000,
	'window': 20,
}


default_fit_parameters = {
	'n_filters': 128,
	'n_layers': 9,
	'expansion': 2,
	'residual_scale': 0.15,
	'name': None,
	'batch_size': 64,
	'in_window': 2114,
	'out_window': 1000,
	'max_jitter': 500,
	'reverse_complement': True,
	'reverse_complement_average': False,
	'summits': False,
	'max_epochs': 20,
	'min_total_steps': 20000,
	'loss_weights': None,
	'muon_lr': 0.025,
	'muon_wd': 0.03,
	'adam_lr': 0.001,
	'adam_wd': 0.0,
	'lw_lr': 0.001,
	'lw_wd': 0.0,
	'lw_momentum': 0.9,
	'n_warmup_epochs': 2,
	'negative_ratio': 0.25,
	'num_workers': 1,
	'num_threads': 4,
	'dtype': 'float32',
	'device': 'cuda',
	'devices': 1,
	'progress_bar': None,
	'early_stopping': None,
	'compile': True,
	'compile_mode': 'max-autotune',
	'verbose': False,
	'training_chroms': training_chroms,
	'validation_chroms': validation_chroms,
	'test_chroms': test_chroms,
	'sequences': None,
	'loci': None,
	'exclusion_lists': None,
	'negatives': None,
	'signals': None,
	'controls': None,
	'training_loader': None,
	'validation_data': None,
	'steps_per_epoch': None,
	'random_state': 0,
	'skip': False,
}


default_evaluate_parameters = {
	'batch_size': 512,
	'in_window': 2114,
	'out_window': 1000,
	'verbose': False,
	'chroms': validation_chroms,
	'reverse_complement_average': False,
	'summits': False,
	'device': 'cuda',
	'dtype': 'float32',
	'exclusion_lists': None,
	'sequences': None,
	'loci': None,
	'signals': None,
	'controls': None,
	'model': None,
	'compile': True,
	'compile_mode': 'max-autotune',
	'performance_filename': 'performance.tsv',
	'skip': False,
}


default_attribute_parameters = {
	'batch_size': 64,
	'in_window': 2114,
	'verbose': False,
	'chroms': training_chroms + validation_chroms,
	'exclusion_lists': None,
	'sequences': None,
	'loci': None,
	'model': None,
	'compile': False,
	'compile_mode': 'max-autotune',
	'algorithm': 'deep_lift_shap',
	'output': 'logcounts',
	'group': 0,
	'attr_window': 400,
	'n_shuffles': 20,
	'warning_threshold': 1e-3,
	'random_state': 0,
	'ohe_filename': 'attributions.ohe.npz',
	'attr_filename': 'attributions.attr.npz',
	'idx_filename': 'attributions.idx.npy',
	'dtype': 'float32',
	'device': 'cuda',
	'fast': True,
	'skip': False,
}


default_seqlet_parameters = {
	'threshold': 0.01,
	'min_seqlet_len': 4,
	'max_seqlet_len': 25,
	'additional_flanks': 3,
	'chroms': training_chroms + validation_chroms,
	'verbose': False,
	'loci': None,
	'ohe_filename': None,
	'attr_filename': None,
	'idx_filename': None,
	'output_filename': 'seqlets.bed',
	'skip': False,
}


default_annotation_parameters = {
	'motifs': None,
	'sequences': None,
	'seqlet_filename': None,
	'n_score_bins': 100,
	'n_median_bins': 1000,
	'n_target_bins': 100,
	'n_cache': 250,
	'reverse_complement': True,
	'n_jobs': -1,
	'output_filename': 'seqlets_annotated.bed',
	'skip': False,
}


default_marginalize_parameters = {
	'batch_size': 512,
	'in_window': 2114,
	'out_window': 1000,
	'verbose': False,
	'chroms': training_chroms,
	'exclusion_lists': None,
	'sequences': None,
	'motifs': None,
	'loci': None,
	'attributions': False,
	'n_loci': 100,
	'shuffle': False,
	'model': None,
	'compile': True,
	'compile_mode': 'max-autotune',
	'output_filename':'marginalize/',
	'random_state':0,
	'minimal': True,
	'device': 'cuda',
	'skip': False,
}


default_pipeline_parameters = {
	# Shared parameters
	'in_window': 2114,
	'out_window': 1000,
	'name': None,
	'model': None,
	'dtype': 'float32',
	'device': 'cuda',

	'compile': True,
	'compile_mode': 'max-autotune',

	# Data parameters
	'batch_size': 512,
	'verbose': True,
	'random_state': 0,

	'exclusion_lists': None,
	'sequences': None,
	'loci': None,
	'negatives': None,
	'signals': None,
	'controls': None,

	'motifs': None,

	'skip': False,
	'dry_run': False,

	# Data processing parameters
	'preprocessing_parameters': {
		'unstranded': False,
		'fragments': False,
		'paired_end': False,
		'pos_shift': 0,
		'neg_shift': 0,
		'scale_factor': 1,
		'read_depth': False,
		'n_jobs': 8,
		'callpeaks_format': None,
		'callpeaks_gsize': 'hs',
		'callpeaks_q': 0.05,
		'verbose': True
	},

	# Fit parameters
	'fit_parameters': {
		'n_filters': 128,
		'n_layers': 9,
		'expansion': 2,
		'residual_scale': 0.15,
		'batch_size': 64,
		'muon_lr': 0.025,
		'muon_wd': 0.03,
		'adam_lr': 0.001,
		'adam_wd': 0.0,
		'lw_lr': 0.001,
		'lw_wd': 0.0,
		'lw_momentum': 0.9,
		'n_warmup_epochs': 2,
		'negative_ratio': 0.25,
		'num_workers': 1,
		'num_threads': 4,
		'devices': 1,
		'progress_bar': None,
		'early_stopping': None,
		'max_jitter': 500,
		'reverse_complement': True,
		'reverse_complement_average': False,
		'max_epochs': 20,
		'min_total_steps': 20000,
		'loss_weights': None,
		'training_chroms': training_chroms,
		'validation_chroms': validation_chroms,
		'test_chroms': test_chroms,
		'sequences': None,
		'loci': None,
		'negatives': None,
		'signals': None,
		'controls': None,
		'verbose': None,
		'random_state': None,
		'summits': False,
	},

	# Attribution parameters
	'attribute_parameters': {
		'batch_size': 64,
		'compile': False,
		'chroms': training_chroms + validation_chroms,
		'algorithm': 'deep_lift_shap',
		'fast': True,
		'output': 'logcounts',
		'group': 0,
		'attr_window': None,
		'n_shuffles': 20,
		'warning_threshold': 1e-3,
		'random_state': None,
		'loci': None,
		'dtype': None,
		'device': None,
		'ohe_filename': None,
		'attr_filename': None,
		'idx_filename': None,
		'verbose': None
	},


	# Seqlet Parameters
	'seqlet_parameters': {
		'threshold': 0.01,
		'min_seqlet_len': 4,
		'max_seqlet_len': 25,
		'additional_flanks': 3,
		'chroms': None,
		'verbose': None,
		'loci': None,
		'ohe_filename': None,
		'attr_filename': None,
		'idx_filename': None,
		'output_filename': None
	},


	# Seqlet Annotation Parameters
	'annotation_parameters': {
		'motifs': None,
		'sequences': None,
		'seqlet_filename': None,
		'n_score_bins': 100,
		'n_median_bins': 1000,
		'n_target_bins': 100,
		'n_cache': 250,
		'reverse_complement': True,
		'n_jobs': -1,
		'output_filename': None
	},


	# Modisco parameters
	'modisco_motifs_parameters': {
		'n_seqlets': 100000,
		'output_filename': None,
		'verbose': None
	},


	# Modisco report parameters
	'modisco_report_parameters': {
		'motifs': None,
		'output_folder': None,
		'verbose': None
	},


	# Marginalization parameters
	'marginalize_parameters': {
		'loci': None,
		'n_loci': 100,
		'attributions': False,
		'batch_size': None,
		'shuffle': False,
		'random_state': None,
		'output_filename': None,
		'motifs': None,
		'minimal': True,
		'device': None,
		'verbose': None
	}
}
