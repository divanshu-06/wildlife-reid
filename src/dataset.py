"""Competition input, deterministic open-set episodes and submission checks."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

NEW = "new_individual"


class Catalogue:
    def __init__(self, directory):
        directory = Path(directory)
        self.train = pd.read_csv(directory / "train.csv", dtype=str)
        self.test = pd.read_csv(directory / "test.csv", dtype=str)
        self.sample = pd.read_csv(directory / "sample_submission.csv", dtype=str)
        keys = pd.read_csv(directory / "miewid_ids.csv", dtype=str)["id"]
        vectors = np.load(directory / "miewid_features.npy", allow_pickle=False)
        self.meta = pd.concat([self.train, self.test], ignore_index=True)
        index = pd.Index(keys).get_indexer(self.meta.id)
        if (not keys.is_unique or not self.meta.id.is_unique or len(keys) != len(index)
                or min(index) < 0 or vectors.shape != (len(keys), 2152)
                or not np.isfinite(vectors).all()):
            raise ValueError("Descriptor index, dimensions or values failed validation.")
        if (not self.sample.id.is_unique or set(self.sample.id) != set(self.test.id)
                or self.train.identity.isna().any()):
            raise ValueError("Missing training label or inconsistent sample submission IDs.")
        digest = hashlib.sha256()
        for name in ["train.csv","test.csv","sample_submission.csv","miewid_ids.csv","miewid_features.npy"]:
            with (directory/name).open("rb") as f:
                digest.update(hashlib.file_digest(f,"sha256").digest())
        self.data_digest = digest.digest()
        self.x = vectors[index].astype(np.float32, copy=False)
        self.y = self.meta.identity.fillna("").to_numpy(str)
        self.sp = self.meta.species.to_numpy(str)
        self.view = self.meta.viewpoint.fillna("missing").to_numpy(str)
        self.train_ix = np.arange(len(self.train))
        self.test_ix = np.arange(len(self.train), len(self.meta))
        if self.train.groupby("identity").species.nunique().max() != 1:
            raise ValueError("Gallery identities must belong to one species.")


def make_episode(data, pool, seed, unknown_fraction=0.12, known_fraction=0.23):
    """Hide whole identities within support bands; sample images from the others."""
    rng = np.random.default_rng(seed)
    gallery, query = [], []
    for species in np.unique(data.sp[pool]):
        rows = pool[data.sp[pool] == species]
        labels, counts = np.unique(data.y[rows], return_counts=True)
        bands = np.digitize(counts, [2, 5, 11, 31, 101])
        unknown = set()
        for band in np.unique(bands):
            band_labels = labels[bands == band]
            expected = len(band_labels) * unknown_fraction
            n = int(np.floor(expected) + (rng.random() < expected % 1))
            unknown.update(rng.choice(band_labels, size=n, replace=False))
        for label in labels:
            members = rng.permutation(rows[data.y[rows] == label])
            if label in unknown:
                query.extend(members)
            else:
                expected = known_fraction * len(members)
                n = min(len(members) - 1, int(np.floor(expected) + (rng.random() < expected % 1)))
                query.extend(members[:n])
                gallery.extend(members[n:])
    return np.sort(gallery), np.sort(query)


def validate_submission(data, frame):
    if frame.columns.tolist() != ["id", "predictions"]:
        raise ValueError("The leaderboard requires id,predictions.")
    if not frame.id.is_unique or frame.id.tolist() != data.sample.id.tolist():
        raise ValueError("Submission IDs differ from the sample or are out of order.")
    species = data.test.set_index("id").species
    allowed = {s: set(g.identity) | {NEW} for s, g in data.train.groupby("species")}
    for key, value in frame.itertuples(index=False, name=None):
        labels = value.split(" ")
        if len(labels) != 5 or len(set(labels)) != 5 or not set(labels) <= allowed[species[key]]:
            raise ValueError(f"Invalid ranked predictions for {key}")
