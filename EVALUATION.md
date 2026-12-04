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
| `val.csv` | 448 | Used to choose between models |
| `test.csv` (newest) | 896 | One final check of the chosen model |

## Evaluate one model

1. Open [notebooks/evaluate_model.ipynb](notebooks/evaluate_model.ipynb).
2. Set `MODEL_NAME` in the config cell.
3. Choose **Restart & Run All**.

Results are saved in `results/<model name>/`. For each of train, val and test there is a picture of the confusion matrix, the scores (`_metrics.json`) and the confusion matrix on one row (`_confusion_flat.csv`).

## Add a model

You can use any [Hugging Face](https://huggingface.co/models) model that works with `AutoTokenizer` and `AutoModelForSequenceClassification`, such as `roberta-base`, `distilbert-base-cased` or `cardiffnlp/twitter-roberta-base`. No code changes are needed.

1. **Train it**: run `python exec/train_model.py --splits_dir $DATA/splits --model_name <name>`. The model is saved as `$DATA/model/github-novielli-<name>`. A `/` in the name becomes `__`. To save it somewhere else, use `--output`, or `--models_dir` to change the folder.
2. **Evaluate it**: set `MODEL_NAME` in the notebook and run it. If you used `--output`, also set `MODEL_PATH`.

`show_models()` at the end of the notebook lists the trained models. To evaluate a model that is not a transformer, write a `SentimentModel` subclass and add it to `REGISTRY` in [api/model_registry.py](api/model_registry.py). The last section of the notebook has an example.

## Compare models

Evaluate each model first. Then open [notebooks/compare_models.ipynb](notebooks/compare_models.ipynb) and choose **Restart & Run All**. It finds all evaluated models, picks the best one by validation macro F1, and reports that model's test result. The pictures of the best model are copied to `results/figures/`.

## Good to know

- **Labels.** Inside the models, 0 is neutral, 1 is positive and 2 is negative. This is defined once, in [api/labels.py](api/labels.py). People only see the words.
- **Validation scores are slightly optimistic**, because training keeps the version of the model that does best on the validation set.
- **Training also prints test scores** and saves them in a metrics file, because Kaiaulu currently reads that file. Use the notebooks to choose a model.
- **Repeated comments.** The dataset has 37 repeated comments. One test comment also appears in the training set and one in the validation set, which is too few to change the conclusions.
