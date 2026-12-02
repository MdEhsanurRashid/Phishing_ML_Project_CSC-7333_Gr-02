"""Train and compare additional classical ML models (Logistic Regression,
K-Nearest Neighbors, Gaussian Naive Bayes, Linear SVM) on the PhiUSIIL
phishing URL dataset. These models are distance/gradient based, so features
are standardized first (unlike the tree models in train.py, which don't
need it).
"""
import time  # for timing how long each model takes to train

import joblib  # for saving trained models to disk
from sklearn.calibration import CalibratedClassifierCV  # wraps LinearSVC to expose predict_proba
from sklearn.linear_model import LogisticRegression  # linear classifier
from sklearn.naive_bayes import GaussianNB  # Gaussian Naive Bayes classifier
from sklearn.neighbors import KNeighborsClassifier  # k-nearest-neighbors classifier
from sklearn.pipeline import Pipeline  # chains preprocessing + model into one object
from sklearn.preprocessing import StandardScaler  # standardizes features to zero mean/unit variance
from sklearn.svm import LinearSVC  # linear support vector classifier

from common import (  # shared helpers/constants from common.py
    MODELS_DIR,
    RANDOM_STATE,
    evaluate,
    load_data,
    load_results,
    save_results,
    split_data,
)


def main():  # entry point: trains all four classical models
    MODELS_DIR.mkdir(exist_ok=True)  # ensure the models directory exists

    df = load_data()  # load and preprocess the dataset
    X_train, X_test, y_train, y_test = split_data(df)  # split into train/test sets

    models = {  # the models to train, keyed by name
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),  # standardize features first
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000, n_jobs=-1, random_state=RANDOM_STATE
                    ),  # allow enough iterations to converge, use all cores
                ),
            ]
        ),
        "knn": Pipeline(
            [
                ("scaler", StandardScaler()),  # standardize features so distances are comparable
                ("clf", KNeighborsClassifier(n_neighbors=7, n_jobs=-1)),  # vote among 7 nearest neighbors
            ]
        ),
        "naive_bayes": Pipeline(
            [("scaler", StandardScaler()), ("clf", GaussianNB())]  # scale, then fit Gaussian NB
        ),
        # LinearSVC scales to this dataset size far better than kernel SVC
        # (which is O(n^2)-O(n^3) and infeasible on ~190k training rows).
        # Wrapped in a calibrator to get predict_proba for ROC-AUC.
        "linear_svm": Pipeline(
            [
                ("scaler", StandardScaler()),  # standardize features first
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(
                            max_iter=5000, dual=False, random_state=RANDOM_STATE
                        ),  # linear SVM; dual=False is faster when n_samples > n_features
                        cv=3,  # 3-fold cross-validation for probability calibration
                    ),
                ),
            ]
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
