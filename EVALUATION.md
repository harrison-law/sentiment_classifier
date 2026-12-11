# Using and evaluating the sentiment models

Run every command from the `sentiment_classifier` folder, with the `sentiment_classifier` conda environment active. The examples expect the data next to this folder:

```
DATA=../rawdata/kaiaulu/sentiment/sentiment_classifier
```

## Get predictions

This is all Kaiaulu needs. The input is a CSV with a `text` column. The output is the same CSV with a `polarity` column that says `negative`, `neutral` or `positive`.

```
python exec/predict.py --input comments.csv --output predictions.csv \
    --model_name bert-base-cased --model_path $DATA/model/github-novielli-bert-base-cased
```

## Prepare the data (once)

```
python exec/make_splits.py --input $DATA/train_dataset/github_novielli.csv --output_dir $DATA/splits
```

This sorts the comments by date and writes three files. Every model is trained and judged on the same files, so the comparison is fair.

| File | Comments | Purpose |
|---|---|---|
| `train.csv` (oldest) | 3136 | The model learns from these |
| `val.csv` | 448 | Used to compare models and catch overfitting |
| `test.csv` (newest) | 896 | One final check of the chosen model |

## Evaluate one model

1. Open [notebooks/evaluate_model.ipynb](notebooks/evaluate_model.ipynb).
2. Set `MODEL_NAME` in the config cell. See [Choose or add a model](#choose-or-add-a-model) for which models you can use.
3. Choose **Restart & Run All**.

Results are saved in `results/<model name>/`. For each of train, val and test there is a picture of the confusion matrix, the scores (`_metrics.json`), the confusion matrix on one row (`_confusion_flat.csv`) and every text with its true and predicted label (`_predictions.csv`).

## Choose or add a model

`MODEL_NAME` is the name of the model to train or evaluate. `show_models()` in the evaluation notebook lists the names that are ready to evaluate. To use a model that is not listed, add it in one of the two ways below.

### Models from Hugging Face

You can use any [Hugging Face](https://huggingface.co/models) model that works with `AutoTokenizer` and `AutoModelForSequenceClassification`, such as `roberta-base`, `distilbert-base-cased` or `cardiffnlp/twitter-roberta-base`. No code changes are needed. For example, to use `distilbert-base-cased`:

1. **Train it**:

   ```
   python exec/train_model.py --splits_dir $DATA/splits --model_name distilbert-base-cased
   ```

   The model is saved as `$DATA/model/github-novielli-distilbert-base-cased`, where the evaluation notebook looks for it. A `/` in the name becomes `__`, e.g. `github-novielli-cardiffnlp__twitter-roberta-base`. To save it somewhere else, use `--output`, or `--models_dir` to change the folder.
2. **Evaluate it**: set `MODEL_NAME = "distilbert-base-cased"` in the notebook and run it. If you used `--output`, also set `MODEL_PATH` to that file. If you used `--models_dir`, set `MODELS_DIR` to that folder.

### Other kinds of models

To evaluate a model that is not a Hugging Face transformer, write a `SentimentModel` subclass in [api/model_registry.py](api/model_registry.py) and add it to `REGISTRY`:

```python
class AlwaysNeutral(SentimentModel):
    def predict(self, texts):
        return ["neutral" for text in texts]

REGISTRY = {
    "always-neutral": lambda models_dir: AlwaysNeutral(),
}
```

`predict()` must return `negative`, `neutral` or `positive` for each text, in the same order. If the model has files to read, also write a `load()` method, which is called once before `predict()`. Then set `MODEL_NAME = "always-neutral"` in the evaluation notebook and run it.

## Compare models

Evaluate each model first. Then open [notebooks/compare_models.ipynb](notebooks/compare_models.ipynb) and choose **Restart & Run All**. It finds all evaluated models and shows their scores, confusion matrices and train-validation gaps side by side.

The notebook does not pick a model for you. No single score is enough, so look at the confusion matrices and all of the metrics together. Compare models on their training and validation results, and use the test results as a final check.

## Good to know

- **Labels.** Inside the models, 0 is neutral, 1 is positive and 2 is negative. This is defined once, in [api/labels.py](api/labels.py). People only see the words.
- **Validation scores are slightly optimistic**, because training keeps the version of the model that does best on the validation set.
- **Training also prints test scores** and saves them in a metrics file, because Kaiaulu currently reads that file. Use the notebooks to compare models.
- **Weighted vs. macro F1.** In the metrics file written by training, `precision`, `recall` and `f1` are *weighted* averages (`"average": "weighted"`), kept for Kaiaulu. The notebooks report *macro* F1, which the file also holds as `macro_f1`. Only compare `macro_f1` with the notebook scores.
- **Cased models now keep their capital letters.** Before this fix, every tokenizer was forced to lowercase. Models trained before the fix (e.g. `bert-base-cased`) should be retrained and evaluated again.
- **The training notebook uses the shared split files.** [notebooks/train_model.ipynb](notebooks/train_model.ipynb) reads `train.csv` and `val.csv` from `SPLITS_DIR` (creating them once if they are missing), so the test texts are never trained on.
- **Repeated comments.** The dataset has 37 repeated comments. One test comment also appears in the training set and one in the validation set, which is too few to change the conclusions.
