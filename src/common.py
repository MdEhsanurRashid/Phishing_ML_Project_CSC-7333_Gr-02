"""Shared data loading and evaluation utilities for the phishing-URL models."""
import json  # for reading/writing the metrics.json results file
from pathlib import Path  # for filesystem paths

import pandas as pd  # for loading/manipulating the dataset as a DataFrame
from sklearn.metrics import (  # classification metrics used to score every model
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split  # for the train/test split

ROOT = Path(__file__).resolve().parents[1]  # project root (one level up from src/)
DATA_PATH = ROOT / "dataset" / "phiusiil_phishing.csv"  # path to the raw dataset
MODELS_DIR = ROOT / "models"  # where trained models are saved/loaded
REPORTS_DIR = ROOT / "reports"  # where metrics/summary outputs are written
METRICS_PATH = REPORTS_DIR / "metrics.json"  # per-model metrics, keyed by model name
SUMMARY_PATH = REPORTS_DIR / "summary.csv"  # combined metrics table across models

# URL/Domain/Title: raw free-text identifiers, not suited for these models.
# URLSimilarityIndex: a similarity-to-known-legitimate-site score that alone
# splits the data at ~98.5 to give near-perfect accuracy on its own -- it is
# almost certainly entangled with however the dataset's ground-truth labels
# were assigned, so it leaks the target rather than predicting it. Verified
# by fitting a depth-3 tree on the full feature set: it reaches 100% test
# accuracy using only URLSimilarityIndex, LineOfCode, and IsHTTPS.
DROP_COLS = ["URL", "Domain", "Title", "URLSimilarityIndex"]  # columns excluded from training
TARGET = "label"  # name of the target/label column
RANDOM_STATE = 42  # fixed seed for reproducible splits/models


def load_data() -> pd.DataFrame:  # loads the dataset and applies preprocessing
    df = pd.read_csv(DATA_PATH)  # read the raw CSV into a DataFrame
    df = df.drop(columns=DROP_COLS)  # drop the leaky/unsuitable columns
    df["TLD"] = df["TLD"].astype("category").cat.codes  # encode TLD strings as integer codes
    return df  # return the cleaned DataFrame


def split_data(df: pd.DataFrame):  # splits a DataFrame into train/test features and labels
    X = df.drop(columns=[TARGET])  # feature matrix (everything except the target)
    y = df[TARGET]  # target/label vector
    return train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )  # 80/20 split, stratified to preserve class balance


def evaluate(name: str, y_test, y_pred, y_proba, train_time_sec: float) -> dict:  # computes and prints metrics for one model
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),  # fraction of correct predictions
        "precision": precision_score(y_test, y_pred),  # true positives / predicted positives
        "recall": recall_score(y_test, y_pred),  # true positives / actual positives
        "f1": f1_score(y_test, y_pred),  # harmonic mean of precision and recall
        "roc_auc": roc_auc_score(y_test, y_proba),  # area under the ROC curve
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),  # TP/FP/TN/FN counts as a list
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True
        ),  # per-class precision/recall/f1 breakdown
        "train_time_sec": train_time_sec,  # wall-clock training time in seconds
    }
    print(
        f"\n=== {name} ===\n"
        f"accuracy={metrics['accuracy']:.4f}  precision={metrics['precision']:.4f} "
        f"recall={metrics['recall']:.4f}  f1={metrics['f1']:.4f}  "
        f"roc_auc={metrics['roc_auc']:.4f}  train_time={train_time_sec:.1f}s"
    )  # print a one-line summary of the metrics
    return metrics  # return the metrics dict to the caller


def load_results() -> dict:  # loads previously saved metrics, if any
    if METRICS_PATH.exists():  # only read if the metrics file already exists
        with open(METRICS_PATH) as f:  # open the existing metrics file
            return json.load(f)  # parse and return the stored results
    return {}  # no prior results, start fresh


def save_results(results: dict) -> None:  # persists the results dict and a summary CSV
    REPORTS_DIR.mkdir(exist_ok=True)  # ensure the reports directory exists
    with open(METRICS_PATH, "w") as f:  # open the metrics file for writing
        json.dump(results, f, indent=2)  # write all per-model metrics as pretty JSON

    summary = pd.DataFrame(
        {
            name: {
                "accuracy": m["accuracy"],  # copy accuracy into the summary row
                "precision": m["precision"],  # copy precision into the summary row
                "recall": m["recall"],  # copy recall into the summary row
                "f1": m["f1"],  # copy f1 into the summary row
                "roc_auc": m["roc_auc"],  # copy roc_auc into the summary row
                "train_time_sec": m["train_time_sec"],  # copy train time into the summary row
            }
            for name, m in results.items()  # build one row per model in results
        }
    ).T.sort_values("f1", ascending=False)  # transpose so models are rows, sort best-first by f1
    summary.to_csv(SUMMARY_PATH)  # write the combined summary table to disk
    print("\n=== Combined summary (all models so far) ===")  # header for console output
    print(summary)  # print the summary table
