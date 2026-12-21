"""Draw the result figures in docs/figures/ from files in this repository.

Usage: python scripts/make_result_figures.py
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
for f in font_manager.findSystemFonts():
    if "Inter-Regular" in f or "Inter-Medium" in f:
        font_manager.fontManager.addfont(f)
if any("Inter" in f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "Inter"

BLUE, GREY = "#257de0", "#a6a6a6"
TEXT1, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def clean(ax, grid_axis="y"):
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=TEXT2, labelsize=9)


# 1. Every public submission, in order (scores from the Kaggle leaderboard / project report).
subs = [("V1", "retrieval +\nRootSIFT", 0.84148, False),
        ("V2", "+ gallery-support\nadjustment", 0.85292, False),
        ("V3", "match graph", 0.88331, True),
        ("Consensus", "kernel + peer\nmodel (not kept)", 0.87923, False),
        ("V5", "reranking", 0.88401, True),
        ("V8", "leopard\nlandmark votes", 0.88734, True)]
fig, ax = plt.subplots(figsize=(9, 3.9), dpi=160)
x = list(range(len(subs)))
ax.plot(x, [s[2] for s in subs], color=GRID, linewidth=2, zorder=1)
for i, (name, desc, score, kept) in enumerate(subs):
    ax.scatter(i, score, s=80 if kept else 50, color=BLUE if kept else GREY, edgecolor="white", linewidth=2, zorder=3)
    ax.annotate(f"{score:.5f}", (i, score), textcoords="offset points", xytext=(0, 10), ha="center",
                fontsize=9.5, color=TEXT1 if kept else TEXT2, fontweight="bold" if kept else "normal")
ax.set_xticks(x, [f"{n}\n{d}" for n, d, _, _ in subs], fontsize=8.5, color=TEXT2)
ax.set_ylim(0.835, 0.895)
ax.set_ylabel("Public MAP@5", color=TEXT2, fontsize=10)
clean(ax)
ax.set_title("Kaggle public MAP@5 for every submission  ·  blue = versions kept in this repo",
             loc="left", fontsize=11, color=TEXT1, pad=12)
fig.text(0.01, 0.01, "Y-axis starts at 0.835 to show the differences between submissions.", fontsize=7.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "map5_progression.png", facecolor="white")
plt.close(fig)

# 2. V8 minus V5 on validation panels. Values are the paired table printed by
#    notebooks/01_v8_replay.ipynb (section 4): 95% CI from 4,000 animal-level resamples.
panels = [("Historical pool (dedup.)", 2859, 0.002478, 0.000183, 0.006016, 16, 1),
          ("Confirmation", 1804, 0.001432, 0.000285, 0.002896, 6, 0),
          ("Larger gallery", 513, 0.008772, 0.000000, 0.028184, 9, 0),
          ("Fresh mixed gallery", 1218, 0.000411, 0.000000, 0.001322, 1, 0),
          ("Mixed gallery check", 915, 0.000765, 0.000000, 0.002149, 2, 0),
          ("Robustness panels", 998, -0.000501, -0.002180, 0.001089, 1, 2),
          ("Final descriptor check", 692, 0.000120, -0.002081, 0.002148, 2, 1)]
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
for k, (name, n, g, lo, hi, w, l) in enumerate(panels):
    y = len(panels) - 1 - k
    ax.plot([lo, hi], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
    ax.scatter(g, y, s=55, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    ax.annotate(f"{g:+.4f}   {w} better / {l} worse, n={n:,}", (hi, y), textcoords="offset points",
                xytext=(8, -3), fontsize=8.5, color=TEXT2)
ax.axvline(0, color="#4d4d4d", linewidth=1)
ax.set_yticks(range(len(panels)), [p[0] for p in reversed(panels)], fontsize=9, color=TEXT2)
ax.set_xlim(-0.004, 0.045)
ax.set_xlabel("Change in MAP@5, V8 − V5 (95% CI, whole animals resampled within species)", fontsize=9, color=TEXT2)
clean(ax, grid_axis="x")
ax.set_title("V8 versus V5 on held-out validation galleries", loc="left", fontsize=11, color=TEXT1, pad=10)
fig.tight_layout()
fig.savefig(OUT / "v8_paired_gains.png", facecolor="white")
plt.close(fig)

# 3. What V8 changed in the submitted test rankings (computed from the two CSVs).
v5 = pd.read_csv(ROOT / "data/frozen/reference/v5.csv", dtype=str).set_index("id").predictions.str.split()
v8 = pd.read_csv(ROOT / "results/submission_v8.csv", dtype=str).set_index("id").predictions.str.split().loc[v5.index]
species = pd.read_csv(ROOT / "data/frozen/reference/test.csv", dtype=str).set_index("id").species
changed = [i for i in v5.index if v5[i] != v8[i]]
counts = {"new_individual → named leopard at rank 1": 0, "Named leopard replaced at rank 1": 0,
          "Reordered below rank 1 only": 0}
for i in changed:
    before, after = v5[i][0], v8[i][0]
    if before == after:
        counts["Reordered below rank 1 only"] += 1
    elif before == "new_individual":
        counts["new_individual → named leopard at rank 1"] += 1
    else:
        counts["Named leopard replaced at rank 1"] += 1
assert set(species.loc[changed]) == {"leopard"}
fig, ax = plt.subplots(figsize=(9, 2.6), dpi=160)
labels, values = list(counts), list(counts.values())
ax.barh(range(len(values))[::-1], values, color=BLUE, height=0.55)
for y, v in zip(range(len(values))[::-1], values):
    ax.annotate(str(v), (v, y), textcoords="offset points", xytext=(6, -4), fontsize=10, color=TEXT1)
ax.set_yticks(range(len(values))[::-1], labels, fontsize=9.5, color=TEXT2)
ax.set_xticks([])
for side in ["top", "right", "bottom", "left"]:
    ax.spines[side].set_visible(False)
ax.tick_params(length=0)
ax.set_title(f"V8 changed {len(changed)} of {len(v5):,} test rankings, all leopards", loc="left",
             fontsize=11, color=TEXT1, pad=10)
fig.tight_layout()
fig.savefig(OUT / "v8_test_changes.png", facecolor="white")
plt.close(fig)
print(counts)
