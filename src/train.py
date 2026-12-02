"""Train and compare Decision Tree, Random Forest, and XGBoost on the
PhiUSIIL phishing URL dataset."""
import time  # for timing how long each model takes to train

import joblib  # for saving trained models to disk
from sklearn.ensemble import RandomForestClassifier  # ensemble of decision trees
from sklearn.tree import DecisionTreeClassifier  # single decision tree model
from xgboost import XGBClassifier  # gradient-boosted tree model

from common import (  # shared helpers/constants from common.py
    MODELS_DIR,
    RANDOM_STATE,
    evaluate,
    load_data,
    load_results,
    save_results,
    split_data,
)


def main():  # entry point: trains all three tree-based models
    MODELS_DIR.mkdir(exist_ok=True)  # ensure the models directory exists

    df = load_data()  # load and preprocess the dataset
    X_train, X_test, y_train, y_test = split_data(df)  # split into train/test sets

    models = {  # the models to train, keyed by name
        "decision_tree": DecisionTreeClassifier(
            max_depth=15, random_state=RANDOM_STATE
        ),  # single tree, depth-limited to avoid overfitting
        "random_forest": RandomForestClassifier(
            n_estimators=300,  # number of trees in the forest
            max_depth=None,  # trees grow until leaves are pure
            n_jobs=-1,  # use all available CPU cores
            random_state=RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            n_estimators=400,  # number of boosting rounds
            max_depth=6,  # max depth per tree
            learning_rate=0.1,  # shrinkage applied to each boosting step
            subsample=0.9,  # fraction of rows sampled per tree
            colsample_bytree=0.9,  # fraction of columns sampled per tree
            eval_metric="logloss",  # metric used internally during training
            n_jobs=-1,  # use all available CPU cores
            random_state=RANDOM_STATE,
        ),
    }

    results = load_results()  # load any previously saved metrics
    for name, model in models.items():  # train and evaluate each model in turn
        start = time.time()  # start the training timer
        model.fit(X_train, y_train)  # fit the model on the training data
        train_time = time.time() - start  # elapsed training time

        y_pred = model.predict(X_test)  # hard class predictions on the test set
        y_proba = model.predict_proba(X_test)[:, 1]  # predicted probability of the positive class
        results[name] = evaluate(name, y_test, y_pred, y_proba, train_time)  # compute and store metrics

        joblib.dump(model, MODELS_DIR / f"{name}.joblib")  # persist the trained model to disk

    save_results(results)  # write updated metrics.json and summary.csv


if __name__ == "__main__":  # only run main() when executed as a script
    main()
