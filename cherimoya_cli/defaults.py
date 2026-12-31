# cherimoya_cli defaults
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

import copy

training_chroms = ["chr2", "chr4", "chr5", "chr7", "chr9", "chr10", "chr11",
	"chr12", "chr13", "chr14", "chr15", "chr16", "chr17", "chr18", "chr19",
	"chr21", "chr22", "chrX", "chrY"]

validation_chroms = ['chr8', 'chr20']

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
	'resume': False,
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
	'signal_dtype': 'auto',
	'control_dtype': 'auto',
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
	'signal_dtype': 'auto',
	'control_dtype': 'auto',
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


def _section(defaults, keys, null=()):
	"""A section of the pipeline's JSON: the defaults of a step's command for
	`keys`, in that order, and null, the pipeline's own value or name, for the
	keys in `null`."""

	return {key: None if key in null else copy.deepcopy(defaults[key])
		for key in keys}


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
	'fit_parameters': _section(default_fit_parameters, (
		'n_filters', 'n_layers', 'expansion', 'residual_scale', 'batch_size',
		'muon_lr', 'muon_wd', 'adam_lr', 'adam_wd', 'lw_lr', 'lw_wd', 'lw_momentum',
		'n_warmup_epochs', 'negative_ratio', 'num_workers', 'num_threads',
		'devices', 'progress_bar', 'resume', 'early_stopping', 'max_jitter',
		'reverse_complement', 'reverse_complement_average', 'max_epochs',
		'min_total_steps', 'loss_weights', 'training_chroms', 'validation_chroms',
		'test_chroms', 'sequences', 'loci', 'negatives', 'signals', 'controls',
		'signal_dtype', 'control_dtype', 'verbose', 'random_state', 'summits',
	), null=('verbose', 'random_state')),

	# Attribution parameters
	'attribute_parameters': _section(default_attribute_parameters, (
		'batch_size', 'compile', 'chroms', 'algorithm', 'fast', 'output', 'group',
		'attr_window', 'n_shuffles', 'warning_threshold', 'random_state', 'loci',
		'dtype', 'device', 'ohe_filename', 'attr_filename', 'idx_filename',
		'verbose',
	), null=('attr_window', 'random_state', 'dtype', 'device', 'ohe_filename',
		'attr_filename', 'idx_filename', 'verbose')),


	# Seqlet Parameters
	'seqlet_parameters': _section(default_seqlet_parameters, (
		'threshold', 'min_seqlet_len', 'max_seqlet_len', 'additional_flanks',
		'chroms', 'verbose', 'loci', 'ohe_filename', 'attr_filename',
		'idx_filename', 'output_filename',
	), null=('chroms', 'verbose', 'output_filename')),


	# Seqlet Annotation Parameters
	'annotation_parameters': _section(default_annotation_parameters, (
		'motifs', 'sequences', 'seqlet_filename', 'n_score_bins', 'n_median_bins',
		'n_target_bins', 'n_cache', 'reverse_complement', 'n_jobs',
		'output_filename',
	), null=('output_filename',)),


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
	'marginalize_parameters': _section(default_marginalize_parameters, (
		'loci', 'n_loci', 'attributions', 'batch_size', 'shuffle', 'random_state',
		'output_filename', 'motifs', 'minimal', 'device', 'verbose',
	), null=('batch_size', 'random_state', 'output_filename', 'device',
		'verbose')),
}
