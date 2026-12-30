# cherimoya_cli negatives command
# Author: Jacob Schreiber <jmschreiber91@gmail.com>


def run(args):
	import pandas

	from tangermeme.io import _read_bed
	from tangermeme.match import extract_matching_loci

	from .._checks import check_loci

	check_loci(args.peaks, args.fasta, all_chroms=True, allow_empty=True)

	loci = args.peaks
	if isinstance(loci, list):
		loci = pandas.concat([_read_bed(fname, [0, 1, 2], ["chrom", "start",
			"end"]) for fname in loci], ignore_index=True)

	matched_loci = extract_matching_loci(
		loci=loci,
		fasta=args.fasta,
		gc_bin_width=args.bin_width,
		max_n_perc=args.max_n_perc,
		bigwig=args.bigwig,
		signal_beta=args.beta,
		in_window=args.in_window,
		out_window=args.out_window,
		chroms=None,
		random_state=getattr(args, "random_state", 0),
		verbose=args.verbose,
		n_jobs=1,
	)

	matched_loci.to_csv(args.output, header=False, sep="\t", index=False)
