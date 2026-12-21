# Wildlife Re-ID: open-set identification of hyenas and leopards

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![Public MAP@5](https://img.shields.io/badge/public%20MAP%405-0.88734-257de0)
![Team](https://img.shields.io/badge/team-3%20people-555)

Given a photo of a spotted hyena or a leopard, return the five most likely individual animals from a catalogue of 550 known individuals, or say `new_individual` if the animal has never been seen before. This was a Kaggle competition for a university machine learning course: [ML Project 3 – Wildlife Re-Identification](https://www.kaggle.com/competitions/projectwild3). We worked as a team of three, "The Akatsuki".

**Final result: 0.88734 public MAP@5** with model V8, on 2,791 test images ([leaderboard](https://www.kaggle.com/competitions/projectwild3/leaderboard)).

![Public MAP@5 by version](docs/figures/map5_progression.png)

## The problem

| Species | Gallery images | Known animals | Test images | Median photos per animal |
|---|---:|---:|---:|---:|
| Spotted hyena | 1,912 | 205 | 1,217 | 6 |
| Leopard | 5,251 | 345 | 1,574 | 3 |
| **Total** | **7,163** | **550** | **2,791** | |

What makes it hard:

- **It's open-set.** Some test animals aren't in the gallery at all, so the model has to choose between "a weak match to a known animal" and "a new animal".
- **Gallery support is very uneven.** Leopard identities range from 1 to 391 reference photos, and 99 leopards have only a single photo. Well-photographed animals get many chances to produce a high similarity by chance.
- **Inputs are features, not images.** The competition supplied 2,152-dimensional global descriptors (MiewID embeddings from a pretrained wildlife re-identification network) and SIFT keypoints/descriptors (about 4.4M keypoints). The pipeline never sees raw pixels, and we didn't train or fine-tune any neural network.

![Catalogue support distribution](docs/figures/catalogue_support.png)

**Metric:** MAP@5. Each query scores 1, 1/2, 1/3, 1/4 or 1/5 depending on where the correct label appears in the five predictions, and 0 if it's missing.

## Approach

```mermaid
flowchart LR
    A[Global descriptors<br/>2,152-d] --> B[Retrieval<br/>species-constrained shortlist]
    S[SIFT keypoints] --> C[RootSIFT + ratio tests<br/>RANSAC similarity/affine]
    S --> D[VLAD / visual words<br/>2-level vocabulary]
    B --> E[Boosted pair classifier<br/>same animal?]
    C --> E
    D --> E
    E --> F[Match graph<br/>gallery + query-query edges]
    F --> G[Identity ranker +<br/>novelty model]
    G --> H[V3 ranking]
    H --> I[V5 reranking<br/>votes, reciprocal peers,<br/>support adjustment]
    I --> J[V8 leopard<br/>landmark votes]
    J --> K[Top-5 + new_individual]
```

1. **Retrieval.** Normalised global descriptors are compared within the query's species. Photo-level scores are collapsed to animal level, so one animal can't fill several of the five slots.
2. **Local verification.** SIFT descriptors are converted to RootSIFT. Candidate pairs are checked with mutual nearest neighbours, ratio tests at 0.65, 0.75, 0.85 and 0.90, and RANSAC similarity and affine fits. Inlier counts and spatial coverage help separate a real coat pattern from a repeated patch.
3. **Match graph (V3).** A two-level vocabulary (128 × 64 words, with PCA to 48 dimensions) proposes extra reference photos directly from local markings. A gradient-boosted classifier, trained on about 1.28M labelled pair occurrences, scores whether two photos show the same animal. The graph combines gallery edges with evidence from other test queries that look alike. An identity ranker and a novelty model then turn this into an open-set ranking.
4. **Reranking (V5).** V3's first guess and the position of `new_individual` are kept fixed. Lower ranks are reordered by

   ```
   score = (V3 vote + 0.12·B + 1.4·P) × exp(0.35·A)
   ```

   where each ranking gives a named animal a positional vote (1.00, 0.60, 0.39, 0.27, 0.19 for ranks 1 to 5).
   - **B** is a backup vote from V1, V2 and the consensus model, a kernel-metric model that scored 0.87923 on its own (weights 0.20, 0.20, 0.60).
   - **P** is evidence from other test photos linked to this one with match score ≥ 0.95 in both directions.
   - **A** is a bounded log ratio of how often other queries vote for an animal versus what its gallery support predicts. An animal that keeps reappearing across the unlabelled batch gains a little.
5. **Landmark votes (V8, leopards only).** Each query keypoint votes for the animal whose reference descriptor beats the closest *rival animal*, with vote strength `1 − sqrt(d_best / d_rival)`. A 4×4 spatial grid caps evidence from repeated texture. An animal needs strong votes in at least two cells before it can be promoted.

### What the stages look like

The first stage, global-descriptor retrieval, usually gets close but not always to the right animal:

![Top-5 retrieval examples](docs/figures/retrieval_examples.jpg)

SIFT verification checks whether the coat pattern actually lines up. Two sightings of the same leopard produce dozens of geometrically consistent keypoint matches. The look-alike that the global descriptor ranked closest produces none:

![SIFT verification example](docs/figures/sift_verification.jpg)

## How we validated (no test labels)

Open-set validation needs examples of animals that are truly absent from the gallery. We built them by **hiding whole animals** from training galleries and using their photos as "unknown" queries. A separate "sparse encounter" setting kept only 1 to 4 references close in feature space and queried with the farthest photos, which simulates a change in appearance. Every model change was compared **paired, query by query**. Confidence intervals come from a bootstrap that **resamples whole animals** within each species, so related photos stay together.

## Results

| Model | What changed | Public MAP@5 |
|---|---|---:|
| V1 | Global retrieval + SIFT verification + novelty score | 0.84148 |
| V2 | Gallery-support adjustment | 0.85292 |
| V3 | Verified image matches and query-neighbour graph | 0.88331 |
| Consensus | Kernel metric + peer messages, tried as a replacement for V3 | 0.87923 (not kept; reused as a vote in V5) |
| V5 | Reranked named alternatives below the first guess | 0.88401 |
| **V8** | **Promoted leopards with distinctive local evidence** | **0.88734** |

The match graph (V2 → V3) brought the biggest jump, +0.030. Most of it came from identifying known animals better.

V8 was tested against V5 on seven held-out validation galleries before submission. It helped on most, but on the final 692-query check the 95% interval (−0.0021 to +0.0021) includes zero:

![V8 vs V5 on validation galleries](docs/figures/v8_paired_gains.png)

We restricted the rule to leopards because on historical splits it helped 16 leopard rankings and hurt 1, while for hyenas it helped 1 and hurt 4. On the test set it changed only 43 of 2,791 ranked lists:

![What V8 changed in the test rankings](docs/figures/v8_test_changes.png)

The full write-up is in [`reports/Project_Report.pdf`](reports/Project_Report.pdf).

## Takeaways

- **Checking local geometry beat adding more global features.** The largest gain (+0.030) came from verifying photo pairs with RootSIFT and RANSAC and letting matching test photos support each other through a graph.
- **Protecting confident answers limits both risk and reward.** V5 never touches the first guess, so it can't break a correct answer, but it also can't fix a wrong one.
- **Some rules only work for one species.** Leopard rosettes give distinctive keypoints; hyena spots didn't, so the landmark rule is leopard-only. That choice was fixed before the final check.
- **Small gains are hard to prove.** With 43 changed rankings out of 2,791, the V8 improvement is real on the leaderboard but its true size is uncertain.

## Repository layout

```
├── notebooks/
│   ├── 01_v8_replay.ipynb        # reproduces the submitted CSV in seconds (no raw data needed)
│   └── 02_full_rebuild.ipynb     # retrains V3 → V5 → V8 from the raw competition features
├── scripts/
│   ├── rebuild.py                # runs the src/ stages in order
│   ├── make_readme_figures.py    # draws the example figures from the training photos
│   └── make_result_figures.py    # draws the score and validation charts
├── src/                          # pipeline modules (~3.7k lines)
├── configs/                      # selected hyperparameters (JSON)
├── data/
│   ├── frozen/                   # candidate scores + experiment grids used by the replay
│   └── README.md                 # where to put the raw competition data
├── results/submission_v8.csv     # the file submitted to Kaggle
├── reports/Project_Report.pdf    # 11-page project report
└── docs/figures/
```

What each part of `src/` does:

| Stage | Modules |
|---|---|
| Data and open-set episodes | `dataset.py`, `episodes.py`, `harder_splits.py`, `robustness_splits.py`, `fresh_confirmation.py`, `last_confirmation.py`, `descriptor_check.py` |
| Global retrieval and ranking models | `retrieval.py`, `model.py`, `evaluation.py` |
| SIFT matching | `sift_store.py`, `sift_match.py`, `sift_words.py`, `sift_episodes.py`, `sift_pairs.py`, `sift_fusion.py`, `sift_fit.py`, `sift_evaluation.py`, `run_sift.py` |
| Match graph (V3) | `visual_kernel.py`, `match_graph_features.py`, `match_graph_model.py`, `graph_trials.py`, `kernel_witness.py`, `robust_choice.py` |
| Reranking, landmark votes, export (V5/V8) | `rank_rules.py`, `finish.py` |

## Running it

```bash
git clone https://github.com/divanshu-06/wildlife-reid.git
cd wildlife-reid
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Quick replay (recommended).** Open `notebooks/01_v8_replay.ipynb` and run all cells. It applies the V8 rule to the frozen candidate scores, recomputes the paired MAP@5 comparisons, writes `results/submission_v8.csv`, and checks its SHA-256 against the submitted file (`74edaa20…a34b`).

**Full rebuild.** Download the data from the [competition page](https://www.kaggle.com/competitions/projectwild3/data), put the files in `data/raw/` and `data/sift/` (see [`data/README.md`](data/README.md)), then run `notebooks/02_full_rebuild.ipynb`, or:

```bash
python scripts/rebuild.py data/raw data/sift work/cache work/output
```

The full rebuild needs about 10 GB of disk space and several hours on a laptop. In our check it reproduced V3 exactly and every V5 and V8 first guess. Lower ranks differed on about 105 queries, so expect a MAP@5 close to the submitted score but not necessarily identical.

## Limitations

- The V5 and V8 gains are small, and their local confidence intervals cross zero. The public score is a single aggregate number and can't tell us which of the 43 changed lists actually helped.
- V8 can push a visually similar known leopard above a correct `new_individual` prediction. This happened once in the final check.
- Private leaderboard performance is unknown.

## Team

Built by **The Akatsuki** as a 3-person team:

- **Parth Choyal**: retrieval and candidate construction. Data loading, gallery/query episodes, global descriptor retrieval, gallery-support adjustment, the metric-based shortlist and graph edge features, and V5 input alignment.
- **Divanshu Jain**: local visual evidence and peer reranking. Reference-pair selection, RootSIFT ratio matching and geometric verification, visual-word retrieval, patch matching within visual words, and V5 reciprocal-neighbour voting rules.
- **Vishant Panad**: open-set ranking, evaluation and export. Combining identity and novelty scores, the unknown-label multiplier, graph-vs-direct comparisons, paired evaluation with animal-level uncertainty, and submission verification.

The final V8 pipeline was a joint team effort.

See also Parth's write-up of the same project, [ParthXplorer/wildlife-reid](https://github.com/ParthXplorer/wildlife-reid), organised by version. Its v1, v2 and v3 are V3, V5 and V8 here and in the report.

## Acknowledgements

The global descriptors, SIFT features, labels and photos were supplied by the organisers of the [course competition](https://www.kaggle.com/competitions/projectwild3). They are not redistributed here. The example photos in `docs/figures/` come from the competition training set.
