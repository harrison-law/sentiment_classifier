# %% [markdown]
# # Compare Sentiment Models
# 
# # Introduction
# 
# This notebook compares every sentiment model that was evaluated with the [evaluate_model.ipynb](./evaluate_model.ipynb) Notebook. It lists their scores and confusion matrices side by side, so we can weigh all of the results and decide which model to use. It uses the **evaluation** module (`api/sentiment_eval.py`) of the sentiment classifier.
# 
# The comparison runs entirely in Python and does not need Kaiaulu. To use a model for predictions in Kaiaulu, pass its name as `model_name` to the pysenti calls in `sentiment_analysis.Rmd`.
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
import matplotlib.pyplot as plt
from IPython.display import display

from api.labels import LABEL_ORDER
from api.sentiment_eval import (
    SPLITS, SPLIT_TITLES, load_all_results, plot_confusion_matrix, unflatten_confusion_matrix,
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
# - **precision_...**: when the model predicts this label, how often it is right.
# - **recall_...**: out of all texts that truly have this label, the share the model found.
# - **f1_...**: combines the precision and recall of this label into one number.

# %%
score_columns = ["accuracy", "macro_f1"] + [
    f"{score}_{label}" for score in ["precision", "recall", "f1"] for label in LABEL_ORDER
]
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
# These limits are rules of thumb, not exact cut-offs. The following code block shows both scores and the gap between them for every model:

# %%
scores = results.pivot(index="model", columns="split", values="macro_f1").reindex(columns=SPLITS).loc[models]

learning = scores[["train", "val"]].rename(columns={"train": "training macro F1", "val": "validation macro F1"})
learning["gap"] = scores["train"] - scores["val"]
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
# # Choosing a Model
# 
# No single score decides which model to use. This notebook does not rank the models, so we look at all of the results above together:
# 
# - **Confusion matrices**: which labels does each model mix up? Labeling a negative comment as positive, for example, may matter more to us than labeling it as neutral.
# - **Accuracy and macro F1**: how well does each model do overall, and when the three labels count equally?
# - **Precision, recall and F1 of each label**: is a model weak on a label that we care about?
# - **Gap between training and validation scores**: does what the model learned carry over to comments it has not seen?
# 
# When the results are close, the models may be about equally good.
# 
# The test set is meant to tell us how a model will do on new comments. If we choose a model because of its test score, we may partly be picking the luckiest one, and its score would look better than it really is. So we compare the models on their training and validation results, and use the test results as a final check.

# %% [markdown]
# # Other Models and Data
# 
# In this notebook, we compared the saved results of every evaluated model. To add a model to this comparison, train it with the [train_model.ipynb](./train_model.ipynb) Notebook, evaluate it with the [evaluate_model.ipynb](./evaluate_model.ipynb) Notebook, and run this notebook again.
# 
# If the data is split again, the old results no longer describe the same data. In that case, every model should be evaluated again on the new split files before it is compared, otherwise the warnings in the Load Evaluation Results section will flag the mismatch.
