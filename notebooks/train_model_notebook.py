# %% [markdown]
# # Train a Sentiment Model
# 
# # Introduction
# 
# This notebook trains **one** sentiment model. The model learns from developer comments that were already labeled as **negative**, **neutral** or **positive**, so that it can label new comments by itself. It uses the **model** (`api/model.py`), **model registry** (`api/model_registry.py`) and **dataset split** (`api/split_dataset.py`) modules of the sentiment classifier.
# 
# The labeled data is divided into three parts, from the oldest comments to the newest:
# 
# | Part | What it is for |
# |---|---|
# | **Training** | The examples the model learns and is updated from |
# | **Validation** | Examples kept aside to compare models and catch overfitting |
# | **Test** | Examples kept aside to test how well a model performs on brand-new data |
# 
# This notebook only trains on the training part, and uses the validation part to decide which version of the model to keep. The trained model is saved where the [evaluate_model.ipynb](./evaluate_model.ipynb) Notebook looks for it, which is the next step after this one.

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
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from api.model import train_model
from api.model_registry import default_model_path
from api.sentiment_eval import SPLITS, load_split, split_path
from api.split_dataset import create_splits, describe_split

# %% [markdown]
# # Project Configuration
# 
# Training a model requires knowing which model to train, where the labeled data is, and where to save the result. Instead of spreading this through the notebook, we keep it in a single code block. Here's the information this Notebook requires:
# 
# ```
# MODEL_NAME:   See EVALUATION.md for how to choose a model
# SPLITS_DIR:   ../rawdata/kaiaulu/sentiment/sentiment_classifier/splits
# MODELS_DIR:   ../rawdata/kaiaulu/sentiment/sentiment_classifier/model
# DATASET_PATH: https://github.com/user-attachments/files/27577408/combined_all_comments.csv
# VAL_FRAC:     0.1
# TEST_FRAC:    0.2
# ```
# 
# `MODEL_NAME` is the model to train. See [Choose or add a model](../EVALUATION.md#choose-or-add-a-model) in EVALUATION.md for which models can be used.
# 
# `SPLITS_DIR` is the folder holding `train.csv`, `val.csv` and `test.csv`. These files are shared with `evaluate_model.ipynb`, so both notebooks should use the same folder. `MODELS_DIR` is the folder where the trained model is saved, as `github-novielli-<MODEL_NAME>`. Both paths are relative to the `sentiment_classifier` folder.
# 
# The last three are only used if the split files in `SPLITS_DIR` do not exist yet. `DATASET_PATH` is the labeled CSV to split, given as a file path or a URL. It must have `text`, `polarity` and `updated_at` columns. `VAL_FRAC` is the fraction of its rows used for validation, and `TEST_FRAC` is the fraction held out for testing. The remaining rows are used for training.
# 
# These are assumptions particular to one training run, not to the codebase, which is why they are kept here. The following code block sets them:

# %%
MODEL_NAME = "roberta-base"
SPLITS_DIR = "../rawdata/kaiaulu/sentiment/sentiment_classifier/splits"
MODELS_DIR = "../rawdata/kaiaulu/sentiment/sentiment_classifier/model"

DATASET_PATH = "https://github.com/user-attachments/files/27577408/combined_all_comments.csv"
VAL_FRAC = 0.1
TEST_FRAC = 0.2

# %% [markdown]
# # Prepare the Data
# 
# Every model should be trained on the **same** split files, which are also the files the evaluation notebook reads. This keeps the test texts out of training, so the scores stay honest and models can be compared fairly.
# 
# If the split files already exist, the following code block uses them as they are. If none of them exist, it creates them once from `DATASET_PATH`, like `exec/make_splits.py` does. If only some of them exist, it stops with an error instead of replacing them:

# %%
splits_dir = REPO / SPLITS_DIR
if all(split_path(splits_dir, split).exists() for split in SPLITS):
    print(f"Using the existing split files in {splits_dir}")
else:
    create_splits(DATASET_PATH, splits_dir, val_frac=VAL_FRAC, test_frac=TEST_FRAC)
    print(f"Created the split files in {splits_dir} from {DATASET_PATH}")

# %% [markdown]
# We then load the three parts. Before training, it is useful to know how many texts of each label every part contains. If one label is much more common than the others in the training set, the model may learn to favor that label:

# %%
data = {split: load_split(splits_dir, split) for split in SPLITS}
for split in SPLITS:
    print(describe_split(split, data[split]))

# %% [markdown]
# # Train the Model
# 
# We can now train the model. The first time a model is used, it is downloaded from Hugging Face. A message that some weights are "newly initialized" is expected: it refers to the part of the model that predicts our three labels, which has not been trained yet.
# 
# Training goes through the training set several times. Each pass is called an **epoch**, and after each one the following is printed:
# 
# - **Train Loss**: how far off the model's predictions were on the training set. Lower is better.
# - **Accuracy**: the share of training texts labeled correctly.
# - **Validation Accuracy** and **F1 Score**: how well the model does on the validation set, which it does not learn from. This F1 is the *weighted* average over the labels, so it should not be compared with the macro F1 in the other notebooks.
# 
# The model is saved whenever its validation F1 score improves, so the saved model is the best epoch, not necessarily the last one. The final table describes the last epoch.
# 
# Note that running this code block again for the same `MODEL_NAME` replaces the model that was saved before:

# %%
saved_path = train_model(
    train_df=data["train"],
    val_df=data["val"],
    model_save_path=str(default_model_path(MODEL_NAME, REPO / MODELS_DIR)),
    model_task=AutoModelForSequenceClassification,
    model_tokenizer=AutoTokenizer,
    model_name=MODEL_NAME,
    history=[],
)
print(f"Saved to {saved_path}")

# %% [markdown]
# # Evaluating the Model
# 
# In this notebook, we trained a single model and saved it to `MODELS_DIR`. The scores printed during training are only a first impression. To see how well the model performs, open the [evaluate_model.ipynb](./evaluate_model.ipynb) Notebook with the same `MODEL_NAME`, `SPLITS_DIR` and `MODELS_DIR`.
# 
# To train another model, change `MODEL_NAME` in the Project Configuration and run this notebook again. Once several models are evaluated, they can be viewed side by side with the [compare_models.ipynb](./compare_models.ipynb) Notebook.


