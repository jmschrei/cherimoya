# plugins.py

"""Functions the `cherimoya fit` tests name in `training_loader` and
`validation_data`, which have to be importable by name to be named.

Each records the arguments it was called with in `CALLS`, which the tests
clear before running.
"""

import torch


CALLS = []


class _Loader(list):
	"""Batches with a length, as Lightning and `fit` read it."""


def training_loader(rank, world_size, n_batches=3, tag=None):
	CALLS.append(("training_loader", rank, world_size, n_batches, tag))
	return _Loader([None] * n_batches)


def validation_data(n_peaks=2, n_negatives=1, controls=False):
	CALLS.append(("validation_data", n_peaks, n_negatives, controls))
	n = n_peaks + n_negatives
	X_ctl = torch.zeros(n, 1, 16) if controls else None
	labels = None
	if n_negatives:
		labels = torch.cat([torch.ones(n_peaks), torch.zeros(n_negatives)])
	return torch.zeros(n, 4, 16), torch.zeros(n, 1, 8), X_ctl, labels


def validation_pair():
	return torch.zeros(1, 4, 16), torch.zeros(1, 1, 8)


def _examples(n, in_window, out_window, seed):
	g = torch.Generator().manual_seed(seed)
	idx = torch.randint(0, 4, (n, in_window), generator=g)
	X = torch.nn.functional.one_hot(idx, 4).permute(0, 2, 1).float()
	y = torch.randint(0, 3, (n, 1, out_window), generator=g).float()
	return X, y


def random_loader(rank, world_size, n=16, batch_size=4, in_window=128,
	out_window=40):
	"""A real loader over random examples, sharded as training expects."""

	from cherimoya.io import ShardedEpochSampler

	X, y = _examples(n, in_window, out_window, seed=0)
	dataset = torch.utils.data.TensorDataset(X, y, torch.ones(n))
	shard = ShardedEpochSampler(n, batch_size, rank=rank,
		world_size=world_size)

	class _Indexed(torch.utils.data.Dataset):
		def __len__(self):
			return n

		def __getitem__(self, pair):
			return dataset[pair[1]]

	return torch.utils.data.DataLoader(_Indexed(), sampler=shard,
		batch_size=shard.local_batch_size)


def random_validation(n=6, in_window=128, out_window=40):
	X, y = _examples(n, in_window, out_window, seed=1)
	return X, y, None, None


class _Unsized(torch.utils.data.IterableDataset):
	def __iter__(self):
		return iter(())


def unsized_loader(rank, world_size):
	"""A loader with no length, as a streaming reader's often is."""

	return torch.utils.data.DataLoader(_Unsized(), batch_size=4)


def empty_loader(rank, world_size):
	"""A loader with a length of zero."""

	return _Loader()


def labelled_validation(labels):
	"""Validation data of the shapes `validation_data` returns, with the
	given labels."""

	n = len(labels)
	return (torch.zeros(n, 4, 16), torch.zeros(n, 1, 8), None,
		torch.tensor(labels))


def mismatched_validation():
	"""Three sequences but two signals."""

	return torch.zeros(3, 4, 16), torch.zeros(2, 1, 8), None, None
