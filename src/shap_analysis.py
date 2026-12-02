"""SHAP explainability analysis for all 8 trained models on the PhiUSIIL
phishing URL dataset.

- Tree models (decision tree, random forest, xgboost) use the exact,
  fast shap.TreeExplainer.
- Everything else (logistic regression, KNN, naive bayes, linear SVM,
  the PyTorch MLP) is a black box to SHAP, so we wrap each one's
  predict_proba in shap.Explainer, which falls back to the model-agnostic
  Permutation explainer. These are much slower, so they use smaller
  background/explain samples.
"""
import time  # for timing each model's SHAP computation

import joblib  # for loading trained sklearn models and the NN scaler
import matplotlib  # plotting library, backend configured below

matplotlib.use("Agg")  # use a non-interactive backend (no display needed, just saved files)
import matplotlib.pyplot as plt  # for building/saving the SHAP plots
import numpy as np  # for array math (e.g. mean absolute SHAP values)
import pandas as pd  # for DataFrames/Series used to hold samples and importances
import shap  # SHAP explainability library
import torch  # needed to load and run the PyTorch MLP

from common import MODELS_DIR, REPORTS_DIR, load_data, split_data  # shared paths/helpers
from train_nn import MLP, DEVICE  # reuse the MLP architecture and device from training

TABLES_DIR = REPORTS_DIR / "tables"  # output directory for the importance tables
SHAP_DIR = REPORTS_DIR / "figures"  # output directory for SHAP plots/tables

TREE_MODELS = ["decision_tree", "random_forest", "xgboost"]  # models explained with TreeExplainer
OTHER_MODELS = ["logistic_regression", "knn", "naive_bayes", "linear_svm"]  # models explained via Permutation

TREE_SAMPLE = 2000  # number of test rows to explain for tree models (fast, so can be larger)
OTHER_EXPLAIN_SAMPLE = 150  # number of test rows to explain for non-tree models (slow, kept small)
OTHER_BACKGROUND_SAMPLE = 50  # size of the background reference set for the Permutation explainer


def make_nn_predict_fn(X_columns):  # builds a predict_proba-style function for the PyTorch MLP
    model = MLP(len(X_columns)).to(DEVICE)  # rebuild the MLP architecture sized to the features
    model.load_state_dict(torch.load(MODELS_DIR / "neural_net_mlp.pt", map_location=DEVICE))  # load trained weights
    model.eval()  # set to evaluation mode (disables dropout/batchnorm updates)
    scaler = joblib.load(MODELS_DIR / "neural_net_mlp_scaler.joblib")  # load the matching feature scaler

    def predict_fn(X):  # the function SHAP will call with candidate feature rows
        X_df = pd.DataFrame(X, columns=X_columns)  # rewrap raw array as a DataFrame with column names
        X_s = scaler.transform(X_df).astype(np.float32)  # scale features the same way as during training
        with torch.no_grad():  # no gradients needed for inference
            logits = model(torch.tensor(X_s).to(DEVICE))  # forward pass through the network
            proba = torch.sigmoid(logits).cpu().numpy()  # convert logits to probabilities
        return proba  # return predicted probabilities to SHAP

    return predict_fn  # hand back the closure for use by shap.Explainer


def to_positive_class(shap_values):
    """Some TreeExplainer outputs are (n_samples, n_features, n_classes)
    for binary classifiers (e.g. plain DecisionTreeClassifier); slice
    down to the positive class so shapes match everywhere else."""
    if shap_values.values.ndim == 3:  # check whether a per-class dimension is present
        return shap_values[..., 1]  # keep only the positive-class SHAP values
    return shap_values  # already 2D, nothing to slice


def plot_and_save(shap_values, X_sample, name):  # renders and saves the two standard SHAP plots
    SHAP_DIR.mkdir(parents=True, exist_ok=True)  # ensure the output directory exists

    plt.figure()  # start a new figure for the bar plot
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)  # mean |SHAP value| per feature
    plt.title(name)  # label the plot with the model name
    plt.tight_layout()  # avoid clipped labels
    plt.savefig(SHAP_DIR / f"{name}_bar.png", dpi=150)  # save the bar plot to disk
    plt.close()  # free the figure

    plt.figure()  # start a new figure for the beeswarm plot
    shap.summary_plot(shap_values, X_sample, show=False)  # per-sample SHAP value distribution per feature
    plt.title(name)  # label the plot with the model name
    plt.tight_layout()  # avoid clipped labels
    plt.savefig(SHAP_DIR / f"{name}_beeswarm.png", dpi=150)  # save the beeswarm plot to disk
    plt.close()  # free the figure


def main():  # entry point: runs SHAP for all 8 models and builds a combined comparison
    SHAP_DIR.mkdir(parents=True, exist_ok=True)  # ensure the output directory exists

    df = load_data()  # load and preprocess the dataset
    X_train, X_test, y_train, y_test = split_data(df)  # split into train/test sets
    feature_names = list(X_train.columns)  # feature names, used to label SHAP outputs

    importances = {}  # collects per-model mean |SHAP value| series for the combined table

    # --- Tree models: exact TreeExplainer ---
    for name in TREE_MODELS:  # loop over the tree-based models
        print(f"\n[{name}] TreeExplainer ...")  # progress message
        start = time.time()  # start timing this model's explanation
        model = joblib.load(MODELS_DIR / f"{name}.joblib")  # load the trained model
        X_sample = X_test.sample(n=TREE_SAMPLE, random_state=42)  # sample test rows to explain
        explainer = shap.TreeExplainer(model)  # exact, tree-structure-aware explainer
        shap_values = to_positive_class(explainer(X_sample))  # compute SHAP values, normalize shape
        plot_and_save(shap_values, X_sample, name)  # render and save bar/beeswarm plots
        importances[name] = pd.Series(
            np.abs(shap_values.values).mean(axis=0), index=feature_names
        )  # mean absolute SHAP value per feature for this model
        print(f"  done in {time.time() - start:.1f}s")  # report elapsed time

    # --- Other models: model-agnostic Permutation explainer ---
    background = shap.sample(X_train, OTHER_BACKGROUND_SAMPLE, random_state=42)  # reference distribution for permutation
    X_sample_other = X_test.sample(n=OTHER_EXPLAIN_SAMPLE, random_state=42)  # rows to explain for non-tree models

    for name in OTHER_MODELS:  # loop over the non-tree models
        print(f"\n[{name}] Permutation explainer (background={OTHER_BACKGROUND_SAMPLE}, "
              f"sample={OTHER_EXPLAIN_SAMPLE}) ...")  # progress message
        start = time.time()  # start timing this model's explanation
        model = joblib.load(MODELS_DIR / f"{name}.joblib")  # load the trained model
        predict_fn = lambda X, m=model: m.predict_proba(X)[:, 1]  # positive-class probability function
        explainer = shap.Explainer(predict_fn, background, feature_names=feature_names)  # model-agnostic explainer
        shap_values = explainer(X_sample_other)  # compute SHAP values for the sampled rows
        plot_and_save(shap_values, X_sample_other, name)  # render and save bar/beeswarm plots
        importances[name] = pd.Series(
            np.abs(shap_values.values).mean(axis=0), index=feature_names
        )  # mean absolute SHAP value per feature for this model
        print(f"  done in {time.time() - start:.1f}s")  # report elapsed time

    # --- Neural net: same Permutation approach via a torch predict_fn ---
    print(f"\n[neural_net_mlp] Permutation explainer ...")  # progress message
    start = time.time()  # start timing the MLP explanation
    nn_predict_fn = make_nn_predict_fn(feature_names)  # build the MLP's predict function
    explainer = shap.Explainer(nn_predict_fn, background, feature_names=feature_names)  # model-agnostic explainer
    shap_values = explainer(X_sample_other)  # compute SHAP values for the sampled rows
    plot_and_save(shap_values, X_sample_other, "neural_net_mlp")  # render and save bar/beeswarm plots
    importances["neural_net_mlp"] = pd.Series(
        np.abs(shap_values.values).mean(axis=0), index=feature_names
    )  # mean absolute SHAP value per feature for the MLP
    print(f"  done in {time.time() - start:.1f}s")  # report elapsed time

    # --- Combined comparison table across all 8 models ---
    combined = pd.DataFrame(importances)  # one column per model, one row per feature
    combined["avg_rank"] = combined.rank(ascending=False).mean(axis=1)  # average importance rank across models
    combined = combined.sort_values("avg_rank")  # sort features from most to least important overall
    TABLES_DIR.mkdir(parents=True, exist_ok=True)  # make sure the tables folder exists
    combined.to_csv(TABLES_DIR / "combined_feature_importance.csv")  # save the combined table

    print("\n=== Top 15 features by average importance rank across all models ===")  # header for console output
    print(combined.head(15).round(4))  # print the top 15 features
    print(f"\nAll plots + combined table saved to {SHAP_DIR}")  # final status message


if __name__ == "__main__":  # only run main() when executed as a script
    main()
