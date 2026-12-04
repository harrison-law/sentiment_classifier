# %% [markdown]
# # Evaluate a Sentiment Model
# 
# # Introduction
# 
# This notebook presents how well **one** sentiment model performs. This is important so we can understand whether a model is actually providing prediction labels that can be trusted. The model reads a developer comment and labels it as **negative**, **neutral** or **positive**. It uses the **evaluation** (`api/sentiment_eval.py`) and **model registry** (`api/model_registry.py`) modules of the sentiment classifier.
# 
# Before using this notebook, the model must have been trained with the [train_model.ipynb](./train_model.ipynb) Notebook, which also divides the labeled data into three parts:
# 
# | Part | What it is for |
# |---|---|
# | **Training** | The examples the model learns and is updated from |
# | **Validation** | Examples kept aside to select the best model and catch overfitting |
# | **Test** | Examples kept aside to test how well a model performs on brand-new data |
# 
# We evaluate the model on each of the three parts in turn, and save the results so several models can later be compared with the [compare_models.ipynb](./compare_models.ipynb) Notebook.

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
import pandas as pd
from IPython.display import display

from api.labels import LABEL_ORDER
from api.model_registry import REGISTRY, default_model_path, list_trained_models, load_registered_model
from api.sentiment_eval import (
    SPLITS, SPLIT_TITLES, compute_metrics, confusion_matrix, flatten_confusion_matrix,
    flatten_metrics, load_split, plot_confusion_matrix, predict, save_results, split_path,
)

# %% [markdown]
# # Project Configuration
# 
# Evaluating a model requires knowing which model to evaluate, where it is saved, and where the data it is evaluated on lives. Instead of spreading this through the notebook, we keep it in a single code block. Here's the information this Notebook requires:
# 
# ```
# MODEL_NAME:  roberta-base
# MODEL_PATH:  None
# SPLITS_DIR:  ../rawdata/kaiaulu/sentiment/sentiment_classifier/splits
# MODELS_DIR:  ../rawdata/kaiaulu/sentiment/sentiment_classifier/model
# RESULTS_DIR: results
# ```
# 
# `MODEL_NAME` can be any [Hugging Face](https://huggingface.co/models) model that works with `AutoModelForSequenceClassification`, once it has been trained with `train_model.ipynb`. By default the trained model is looked up in `MODELS_DIR` as `github-novielli-<MODEL_NAME>`. `MODEL_PATH` is only needed if the model was saved elsewhere.
# 
# `SPLITS_DIR` is the folder holding `train.csv`, `val.csv` and `test.csv`. Every model should be evaluated on the **same** split files, otherwise their scores cannot be compared fairly. `RESULTS_DIR` is where the scores and pictures are saved, and where the comparison notebook looks for them. All paths are relative to the `sentiment_classifier` folder.
# 
# These are assumptions particular to one evaluation run, not to the codebase, which is why they are kept here. The following code block sets them:

# %%
MODEL_NAME = "roberta-base"
MODEL_PATH = None

# Folders, relative to the sentiment_classifier folder
SPLITS_DIR = "../rawdata/kaiaulu/sentiment/sentiment_classifier/splits" 
MODELS_DIR = "../rawdata/kaiaulu/sentiment/sentiment_classifier/model"
RESULTS_DIR = "results"

# %% [markdown]
# # Evaluating Other Models
# 
# In this notebook, we evaluate a single model on the training, validation and test sets. To find the best model, we repeat this for each candidate by changing `MODEL_NAME` in the Project Configuration, and then compare the saved results with the [compare_models.ipynb](./compare_models.ipynb) Notebook.
# 
# ## Models from Hugging Face
# 
# Any [Hugging Face](https://huggingface.co/models) model that works with `AutoTokenizer` and `AutoModelForSequenceClassification` can be used by name, without code changes. For example, to use `distilbert-base-cased`, we first train it from the `sentiment_classifier` folder:
# 
# ```
# python exec/train_model.py --splits_dir ../rawdata/kaiaulu/sentiment/sentiment_classifier/splits \
#     --model_name distilbert-base-cased
# ```
# 
# The model is saved as `MODELS_DIR/github-novielli-distilbert-base-cased`, where this notebook looks for it. A `/` in the name becomes `__`, e.g. `github-novielli-cardiffnlp__twitter-roberta-base`. We then set `MODEL_NAME = "distilbert-base-cased"` in the Project Configuration and run this notebook again. If the model was saved somewhere else with `--output`, `MODEL_PATH` should also be set to that file.
# 
# ## Other Kinds of Models
# 
# Any other kind of model can be added by writing a class with `load()` and `predict()` in [api/model_registry.py](../api/model_registry.py), and adding it to `REGISTRY`:
# 
# ```python
# class AlwaysNeutral(SentimentModel):
#     def predict(self, texts):
#         return ["neutral" for text in texts]
# 
# # in REGISTRY:
# "always-neutral": lambda models_dir: AlwaysNeutral(),
# ```
# 
# ## Available Models
# 
# The following code block lists the model names that can currently be used as `MODEL_NAME`:

# %%
def show_models():
    """List the model names that can be used as MODEL_NAME."""
    names = sorted(set(REGISTRY) | set(list_trained_models(REPO / MODELS_DIR)) | {MODEL_NAME})
    for name in names:
        if name in REGISTRY:
            status = "ready (registered)"
        elif default_model_path(name, REPO / MODELS_DIR).exists():
            status = "ready"
        else:
            status = "not trained yet"
        print(f"{name:40} {status}")
    print("\nAny other Hugging Face model can be used too, after training it with exec/train_model.py.")

show_models()

# %% [markdown]
# # Load Model and Data
# 
# Our first step is to load the trained model, and the three parts of the data it will be evaluated on:

# %%
model = load_registered_model(
    MODEL_NAME, REPO / MODELS_DIR, saved_path=None if MODEL_PATH is None else REPO / MODEL_PATH
)
data = {split: load_split(REPO / SPLITS_DIR, split) for split in SPLITS}

# %% [markdown]
# Before looking at any scores, it is useful to know how many texts of each label every part contains. If one label is much more common than the others, a model can reach a high accuracy by mostly predicting that label.

# %%
print(f"Loaded {MODEL_NAME}. Number of texts per label:")
pd.DataFrame(
    {SPLIT_TITLES[split]: df["polarity"].value_counts().reindex(LABEL_ORDER) for split, df in data.items()}
).rename_axis("Label")

# %% [markdown]
# # Reading a Confusion Matrix
# 
# For each part of the data, we present the results as a **confusion matrix**. Pick a row: it holds all the texts whose **true** label is that word. Going across, we see which labels the model **predicted** for them. Each row adds up to 100%, and the number of texts is in parentheses.
# 
# - **Diagonal** cells (top left to bottom right) are correct predictions. Darker is better.
# - All **other** cells are mistakes. Lighter is better.
# 
# Two scores are printed under each matrix:
# 
# - **Accuracy**: the share of texts labeled correctly.
# - **Macro F1**: a score from 0 to 1 that gives the three labels equal weight, so a model cannot score well by doing well only on the most common label.
# 
# Since we repeat the same steps for every part of the data, the following code block groups them in one function. It predicts the labels, draws the confusion matrix and prints the two scores:

# %%
predictions = {}
counts = {}
metrics = {}

def evaluate(split):
    """Predict one part of the data, draw its confusion matrix and print the main scores."""
    y_true = data[split]["polarity"].tolist()
    predictions[split] = predict(model, data[split]["text"])
    counts[split] = confusion_matrix(y_true, predictions[split])
    metrics[split] = compute_metrics(y_true, predictions[split])

    plot_confusion_matrix(counts[split], MODEL_NAME, split)
    plt.show()
    print(f"Accuracy: {metrics[split]['accuracy']:.1%}   Macro F1: {metrics[split]['macro_f1']:.3f}")

# %% [markdown]
# # Training Set
# 
# The first question is: **can the model learn?** If performance is poor on the data it was trained on, the model isn't learning the task.

# %%
evaluate("train")

# %% [markdown]
# # Validation Set
# 
# The second question is: **can the model generalize to data it hasn't seen?** A model almost always scores a little lower here than on the training set.
# 
# Note that validation scores can be slightly optimistic, because training also used the validation set to decide which version of the model to keep.

# %%
evaluate("val")

# %% [markdown]
# ## Overfitting
# 
# A validation score much lower than the training score is called **overfitting**: the model memorized its training examples instead of learning what makes a comment negative, neutral or positive. Let's compare the two directly:

# %%
gap = metrics["train"]["macro_f1"] - metrics["val"]["macro_f1"]
print(f"Training macro F1:   {metrics['train']['macro_f1']:.3f}")
print(f"Validation macro F1: {metrics['val']['macro_f1']:.3f}")
print(f"Gap:                 {gap:+.3f}")

# %% [markdown]
# # Test Set
# 
# The test set is the **final, unbiased check**, and it should only be looked at once a model has been chosen. If we use the test set to choose, it stops being a fair check. Models should be chosen with the validation set instead.

# %%
evaluate("test")

# %% [markdown]
# # All Scores
# 
# Accuracy and macro F1 summarize the model in one number each. For a finer view, we also present per-label scores:
# 
# - **Precision** of a label: when the model predicts this label, how often is it right?
# - **Recall** of a label: out of all texts that truly have this label, how many did the model find?
# - **F1** combines precision and recall into one number.

# %%
summary = pd.DataFrame({SPLIT_TITLES[split]: flatten_metrics(metrics[split]) for split in SPLITS}).T
summary = summary.rename(columns={"n": "texts"}).T
summary.style.format(precision=3).format("{:.0f}", subset=pd.IndexSlice[["texts"], :])

# %% [markdown]
# # Confusion Matrices as Rows
# 
# To compare models later, the confusion matrices are flattened into one row per part of the data, with one column per **true:predicted** pair. These are the rows the comparison notebook reads. We show them in two tables: the first holds the counts and the second the percentages. For example, `negative:neutral` in the first table is how many negative texts were predicted as neutral, and in the second table it is the percentage of negative texts that were predicted as neutral. They are displayed on their side here so that they fit on the screen.

# %%
flat = pd.concat([flatten_confusion_matrix(counts[split], MODEL_NAME, split) for split in SPLITS], ignore_index=True)
flat_table = flat.set_index("split").drop(columns="model").T

for kind, number_format in [("count", "{:.0f}"), ("percent", "{:.1f}%")]:
    kind_table = flat_table[flat_table.index.str.endswith(f"_{kind}")]
    kind_table = kind_table.rename(index=lambda name: name.removesuffix(f"_{kind}"))
    display(kind_table.style.set_caption(f"{MODEL_NAME}: {kind}s").format(number_format))

# %% [markdown]
# # Saving Results
# 
# Finally, we save the predictions, scores and confusion matrix pictures of every part to `RESULTS_DIR/<MODEL_NAME>/`. Running this notebook again for the same model replaces them.

# %%
for split in SPLITS:
    folder = save_results(
        MODEL_NAME, split, data[split]["polarity"].tolist(), predictions[split],
        results_dir=REPO / RESULTS_DIR, data_path=split_path(REPO / SPLITS_DIR, split),
    )

print(f"Saved in {folder.relative_to(REPO)}/:")
for path in sorted(folder.iterdir()):
    print("  ", path.name)


