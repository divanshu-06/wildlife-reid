# Data

## `frozen/` (included)

These are intermediate outputs of our own pipeline, used by `notebooks/01_v8_replay.ipynb`:

- `scores/*.npz`: for each validation panel and the test set, by species, the V5 ranks, calibrated candidate scores and ten SIFT landmark statistics per candidate. Validation panels include their simulated labels. The test tables contain no labels.
- `grids/*.csv`: results of the four V8 hyperparameter searches (calibration, reconstruction, encounters, landmarks).
- `reference/`: submission row order, test IDs with species, the identity catalogue, the V5 submission, and the IDs used for model selection.

## Raw competition data (not included)

The full rebuild needs the original competition files, which belong to the organisers and are not redistributed here. Download them from the [Kaggle competition data page](https://www.kaggle.com/competitions/projectwild3/data) (you may need to join the competition first):

| Download | Size | Used for |
|---|---:|---|
| `reid_student_data_main.zip` | 79 MB | labels, test list, sample submission, global descriptors |
| `sift_features_train_npz.zip` | 345 MB | SIFT keypoints + descriptors, 7,163 train images |
| `sift_features_test_npz.zip` | 129 MB | SIFT keypoints + descriptors, 2,791 test images |
| `train_images_hyena.zip`, `train_images_leopard.zip` | 99 + 290 MB | photos (only for the README figures; the model never uses pixels) |

Set them up like this:

```bash
mkdir -p data/raw data/sift
unzip reid_student_data_main.zip -d data/raw
# the SIFT zips are already .npz archives; they only need the name the loader expects
cp sift_features_train_npz.zip data/sift/sift_features_train.npz
cp sift_features_test_npz.zip  data/sift/sift_features_test.npz
```

which gives

```
data/raw/
├── train.csv
├── test.csv
├── sample_submission.csv
├── miewid_ids.csv
└── miewid_features.npy
data/sift/
├── sift_features_train.npz
└── sift_features_test.npz
```

To redraw the README figures you also need the photos and the unpacked train SIFT files:

```bash
mkdir -p data/fig/main data/fig/img data/fig/sift
unzip reid_student_data_main.zip -d data/fig/main
unzip train_images_hyena.zip -d data/fig/img && unzip train_images_leopard.zip -d data/fig/img
unzip sift_features_train_npz.zip -d data/fig/sift
python scripts/make_readme_figures.py data/fig docs/figures
```

Alternatively, set the environment variables `WILDLIFE_DATA` and `WILDLIFE_SIFT` to wherever the files live.
