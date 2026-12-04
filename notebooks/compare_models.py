# %% [markdown]
# # Compare Sentiment Models
# 
# # Introduction
# 
# This notebook compares every sentiment model that was evaluated with the [evaluate_model.ipynb](./evaluate_model.ipynb) Notebook, and selects the best one. It uses the **evaluation** module (`api/sentiment_eval.py`) of the sentiment classifier.
# 
# Because it only reads the results that were already saved, and does not run any model, this notebook runs in seconds.

# %%
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore", category=FutureWarning)  # library notices, not about the results

seed = 1
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Find the sentiment_classifier folder, whether Jupyter started there or in notebooks/
REPO = Path.cwd() if (Path.cwd() / "api").exists() else Path.cwd().parent
sys.path.insert(0, str(REPO))

# %% [markdown]
# # Libraries
# 
# Please ensure the packages in `env.yml` are installed (see the README.md for details). The following code block loads them, along with the sentiment classifier's own modules:

# %%
import shutil

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

from api.labels import LABEL_ORDER
from api.sentiment_eval import (
    SPLITS, SPLIT_TITLES, load_all_results, pick_best_model, plot_confusion_matrix, unflatten_confusion_matrix,
)

# %% [markdown]
# # Project Configuration
# 
# This Notebook only requires one piece of information: the folder where `evaluate_model.ipynb` saved its results.
# 
# ```
# RESULTS_DIR: results
# ```
# 
# The path is relative to the `sentiment_classifier` folder. Every subfolder of `RESULTS_DIR` holds the results of one model, so evaluating a new model is enough for it to appear in this comparison. The following code block sets it:

# %%
RESULTS_DIR = "results"   # relative to the sentiment_classifier folder

# %% [markdown]
# # Load Evaluation Results
# 
# Our first step is to load the saved results of every model. A comparison is only fair if every model was evaluated on the same data, so we also warn about models that are missing a part of the data, or that were evaluated on different split files:

# %%
results = load_all_results(REPO / RESULTS_DIR)
models = sorted(results["model"].unique())
print(f"Found {len(models)} evaluated model(s): {', '.join(models)}")

# Warn about anything that would make the comparison unfair or incomplete
for split in SPLITS:
    rows = results[results["split"] == split]
    missing = sorted(set(models) - set(rows["model"]))
    if missing:
        print(f"WARNING: no {split} results for {', '.join(missing)}. Run evaluate_model.ipynb again for them.")
    if rows["data_fingerprint"].nunique(dropna=False) > 1:
        print(f"WARNING: models were evaluated on different {split} data, so their scores cannot be compared fairly.")

# %% [markdown]
# # Comparison Table
# 
# We start with one row per model and part of the data. All scores go from 0 to 1, and higher is better.
# 
# - **accuracy**: share of texts labeled correctly.
# - **macro_f1**: overall score that gives the three labels equal weight.
# - **recall_...**: out of all texts that truly have this label, the share the model found.

# %%
score_columns = ["accuracy", "macro_f1"] + [f"recall_{label}" for label in LABEL_ORDER]
table = results.set_index(["model", "split"])[["n"] + score_columns].rename(columns={"n": "texts"})
table.style.format("{:.3f}", subset=score_columns)

# %% [markdown]
# ## Confusion Matrices as Rows
# 
# The table above summarizes each model in a few numbers. The full confusion matrices are also available as rows, with one column per **true:predicted** pair. They are split into two tables: the first holds the counts and the second the percentages. For example, `negative:neutral` in the second table is the percentage of negative texts that were predicted as neutral.

# %%
flat_table = results.set_index(["model", "split"])

for kind, number_format in [("count", "{:.0f}"), ("percent", "{:.1f}%")]:
    columns = [column for column in flat_table.columns if ":" in column and column.endswith(f"_{kind}")]
    kind_table = flat_table[columns].rename(columns=lambda name: name.removesuffix(f"_{kind}"))
    display(kind_table.style.set_caption(f"Confusion matrix {kind}s").format(number_format))

# %% [markdown]
# # Confusion Matrices Side by Side
# 
# Rows of numbers are hard to compare by eye, so let's draw the confusion matrices of all models next to each other, one figure per part of the data. Each row of a matrix is a true label, and each column is what the model predicted. The diagonal holds the correct predictions.

# %%
for split in SPLITS:
    rows = results[results["split"] == split]
    if rows.empty:
        continue
    # At most 3 matrices next to each other, so that the numbers stay readable
    n_cols = min(3, len(rows))
    n_rows = -(-len(rows) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows), squeeze=False, layout="constrained")
    for ax in axes.flat[len(rows):]:
        ax.set_visible(False)
    for ax, (_, row) in zip(axes.flat, rows.iterrows()):
        plot_confusion_matrix(unflatten_confusion_matrix(row), row["model"], split, ax=ax)
    fig.suptitle(f"{SPLIT_TITLES[split]} set", fontsize=16)
    plt.show()

# %% [markdown]
# The color scale is the same in every matrix, so darker on the diagonal always means better, and matrices can be compared directly.
# 
# # Learning and Generalization
# 
# Comparing the training and validation scores of a model tells us whether it learned the task, and whether what it learned carries over to comments it has not seen:
# 
# - **Training score low** (below about 0.70): the model has not learned the task. This is **underfitting**.
# - **Training score much higher than validation score** (gap above about 0.10): the model memorized its training examples. This is **overfitting**. A gap between 0.05 and 0.10 is **some overfitting**.
# - **Both high and close together**: this is what we want.
# 
# These limits are rules of thumb, not exact cut-offs. The following code block applies them to every model, and plots both scores:

# %%
scores = results.pivot(index="model", columns="split", values="macro_f1").reindex(columns=SPLITS).loc[models]

def describe(row):
    """Apply the rules of thumb above to one model's training and validation macro F1."""
    if pd.isna(row["train"]) or pd.isna(row["val"]):
        return "results missing"
    gap = row["train"] - row["val"]
    if row["train"] < 0.70:
        return "underfitting"
    if gap > 0.10:
        return "overfitting"
    if gap > 0.05:
        return "some overfitting"
    return "good"

learning = scores[["train", "val"]].rename(columns={"train": "training macro F1", "val": "validation macro F1"})
learning["gap"] = scores["train"] - scores["val"]
learning["reading"] = scores.apply(describe, axis=1)
display(learning.style.format(precision=3))

fig, ax = plt.subplots(figsize=(8, 1.4 + 0.6 * len(models)), layout="constrained")
positions = list(range(len(models)))
ax.hlines(positions, scores["val"], scores["train"], color="#c3c2b7", linewidth=2, zorder=1)
ax.scatter(scores["train"], positions, s=80, color="#2a78d6", label="Training", zorder=2)
ax.scatter(scores["val"], positions, s=80, color="#eb6834", marker="D", label="Validation", zorder=2)
ax.set_yticks(positions, models)
ax.invert_yaxis()
ax.margins(y=0.4)
ax.set_xlim(0, 1.02)
ax.set_xlabel("Macro F1 (a longer line means a bigger gap)")
ax.grid(axis="x", color="#e5e4df")
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
ax.set_title("Training and validation scores")
plt.show()

# %% [markdown]
# In the plot, a longer line between the two markers of a model means a bigger gap between its training and validation scores, and therefore more overfitting.
# 
# # Selecting the Best Model
# 
# We select the best model with one rule: **the best model is the one with the highest macro F1 on the validation set.** If two models tie, the higher validation accuracy wins.
# 
# Why not choose with the test set? The test set is meant to tell us how the chosen model will do on new comments. If we picked the model with the best test score, we would partly be picking the luckiest one, and its score would look better than it really is. So we choose with the validation set first, and only then look at the test score of the chosen model.

# %%
best = pick_best_model(results)

ranking = results[results["split"] == "val"].sort_values(
    ["macro_f1", "accuracy", "model"], ascending=[False, False, True]
)[["model", "macro_f1", "accuracy"]]
ranking.insert(0, "rank", range(1, len(ranking) + 1))
print("Ranking on the validation set:")
display(ranking.style.format(precision=3).hide(axis="index"))
print(f"Best model: {best}")

# %% [markdown]
# # Saving Figures of the Best Model
# 
# To make the results easy to share, we copy the confusion matrices of the best model to `RESULTS_DIR/figures/`. Figures from an earlier run are replaced.

# %%
figures_dir = REPO / RESULTS_DIR / "figures"
figures_dir.mkdir(exist_ok=True)
for old_figure in figures_dir.glob("*_confusion_matrix.png"):
    old_figure.unlink()

safe_name = best.replace("/", "__")
for split in SPLITS:
    source = REPO / RESULTS_DIR / safe_name / f"{split}_confusion_matrix.png"
    if source.exists():
        shutil.copy(source, figures_dir / f"{safe_name}_{split}_confusion_matrix.png")

for path in sorted(figures_dir.glob("*.png")):
    print(path.relative_to(REPO))

# %% [markdown]
# # Conclusion
# 
# The following code block summarizes the comparison in words: which model is best and by how much, whether it overfits, and how it performs on the test set.

# %%
def best_row(split):
    rows = results[(results["model"] == best) & (results["split"] == split)]
    return None if rows.empty else rows.iloc[0]

val, test, train = best_row("val"), best_row("test"), best_row("train")
lines = []

if len(ranking) == 1:
    lines.append(
        f"**Only one model has validation results: {best}.** It is listed as best because there was nothing to "
        "compare it with. Evaluate more models with evaluate_model.ipynb to get a real comparison."
    )
else:
    second = ranking.iloc[1]
    lines.append(
        f"**The best model is {best}.** It has the highest validation macro F1 of the {len(ranking)} models: "
        f"{val['macro_f1']:.3f}, compared with {second['macro_f1']:.3f} for {second['model']} in second place."
    )
    if val["macro_f1"] - second["macro_f1"] < 0.02:
        lines.append(
            f"The difference is small for {int(val['n'])} validation texts, so the two may be about equally good."
        )

if train is not None:
    reading = describe(scores.loc[best])
    gap = train["macro_f1"] - val["macro_f1"]
    messages = {
        "good": "so it does about as well on comments it has not seen",
        "overfitting": "which is a clear sign of overfitting",
        "some overfitting": "which points to some overfitting",
        "underfitting": "and its training score is low, so it has not learned the task well",
    }
    lines.append(f"It scores {train['macro_f1']:.3f} on the training set, a gap of {gap:+.3f}, {messages[reading]}.")

if test is None:
    lines.append("It has no test results yet. Run evaluate_model.ipynb again for this model.")
else:
    recalls = {label: test[f"recall_{label}"] for label in LABEL_ORDER}
    strongest, weakest = max(recalls, key=recalls.get), min(recalls, key=recalls.get)
    lines.append(
        f"**Final result on the test set:** it labels **{test['accuracy']:.1%}** of {int(test['n'])} comments "
        f"correctly (macro F1 {test['macro_f1']:.3f}). It finds {strongest} comments most reliably "
        f"({recalls[strongest]:.1%} of them) and {weakest} comments least reliably ({recalls[weakest]:.1%})."
    )

Markdown("\n\n".join(lines))

# %% [markdown]
# # Other Models and Data
# 
# In this notebook, we compared the saved results of every evaluated model and selected the best one using the validation set. To add a candidate to this comparison, train it with the [train_model.ipynb](./train_model.ipynb) Notebook, evaluate it with the [evaluate_model.ipynb](./evaluate_model.ipynb) Notebook, and run this notebook again.
# 
# If the data is split again, the old results no longer describe the same data. In that case, every model should be evaluated again on the new split files before it is compared, otherwise the warnings in the Load Evaluation Results section will flag the mismatch.


