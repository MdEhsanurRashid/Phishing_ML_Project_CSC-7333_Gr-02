"""Train a feed-forward neural network (PyTorch MLP) on the PhiUSIIL
phishing URL dataset."""
import time  # for timing how long training takes

import joblib  # for saving the fitted scaler to disk
import numpy as np  # for array/dtype conversions
import torch  # core PyTorch library
import torch.nn as nn  # neural network building blocks
from sklearn.preprocessing import StandardScaler  # standardizes features to zero mean/unit variance
from torch.utils.data import DataLoader, TensorDataset  # batching utilities for training

from common import (  # shared helpers/constants from common.py
    MODELS_DIR,
    RANDOM_STATE,
    evaluate,
    load_data,
    load_results,
    save_results,
    split_data,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # use GPU if available, else CPU
EPOCHS = 30  # number of full passes over the training data
BATCH_SIZE = 512  # number of samples per training batch
LR = 1e-3  # learning rate for the optimizer


class MLP(nn.Module):  # the feed-forward network architecture
    def __init__(self, n_features: int):  # n_features: size of the input feature vector
        super().__init__()  # initialize the base nn.Module
        self.net = nn.Sequential(
            nn.Linear(n_features, 128),  # input layer -> 128 hidden units
            nn.ReLU(),  # nonlinearity
            nn.BatchNorm1d(128),  # normalize activations for stable training
            nn.Dropout(0.2),  # randomly zero 20% of units to reduce overfitting
            nn.Linear(128, 64),  # 128 -> 64 hidden units
            nn.ReLU(),  # nonlinearity
            nn.BatchNorm1d(64),  # normalize activations
            nn.Dropout(0.2),  # dropout again
            nn.Linear(64, 1),  # output layer -> single logit
        )

    def forward(self, x):  # defines the forward pass
        return self.net(x).squeeze(-1)  # run through the network, drop the trailing size-1 dim


def to_loader(X, y, batch_size, shuffle):  # wraps numpy arrays into a PyTorch DataLoader
    X_t = torch.tensor(X, dtype=torch.float32)  # convert features to a float32 tensor
    y_t = torch.tensor(y, dtype=torch.float32)  # convert labels to a float32 tensor
    return DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=shuffle)  # batch and optionally shuffle


def main():  # entry point: trains and evaluates the MLP
    MODELS_DIR.mkdir(exist_ok=True)  # ensure the models directory exists
    torch.manual_seed(RANDOM_STATE)  # seed PyTorch's RNG for reproducibility

    df = load_data()  # load and preprocess the dataset
    X_train, X_test, y_train, y_test = split_data(df)  # split into train/test sets

    scaler = StandardScaler()  # feature scaler fit only on training data
    X_train_s = scaler.fit_transform(X_train).astype(np.float32)  # fit and scale training features
    X_test_s = scaler.transform(X_test).astype(np.float32)  # scale test features using the same fit
    y_train_a = y_train.to_numpy().astype(np.float32)  # training labels as a float32 numpy array
    y_test_a = y_test.to_numpy().astype(np.float32)  # test labels as a float32 numpy array

    train_loader = to_loader(X_train_s, y_train_a, BATCH_SIZE, shuffle=True)  # batched, shuffled training data

    model = MLP(X_train_s.shape[1]).to(DEVICE)  # build the model sized to the feature count, move to device
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)  # Adam optimizer over the model's parameters
    criterion = nn.BCEWithLogitsLoss()  # binary cross-entropy loss computed from raw logits

    print(f"Training MLP on {DEVICE} for {EPOCHS} epochs...")  # announce training start
    start = time.time()  # start the training timer
    for epoch in range(1, EPOCHS + 1):  # loop over training epochs
        model.train()  # set the model to training mode (enables dropout/batchnorm updates)
        total_loss = 0.0  # accumulator for this epoch's total loss
        for xb, yb in train_loader:  # iterate over mini-batches
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)  # move batch to the training device
            optimizer.zero_grad()  # clear gradients from the previous step
            logits = model(xb)  # forward pass -> raw logits
            loss = criterion(logits, yb)  # compute the loss against true labels
            loss.backward()  # backpropagate gradients
            optimizer.step()  # update model weights
            total_loss += loss.item() * xb.size(0)  # accumulate loss weighted by batch size
        if epoch % 5 == 0 or epoch == 1:  # log progress every 5 epochs and on the first epoch
            print(f"  epoch {epoch:3d}  loss={total_loss / len(train_loader.dataset):.4f}")  # print average epoch loss
    train_time = time.time() - start  # total elapsed training time

    model.eval()  # set the model to evaluation mode (disables dropout, freezes batchnorm stats)
    with torch.no_grad():  # disable gradient tracking for inference
        X_test_t = torch.tensor(X_test_s, dtype=torch.float32).to(DEVICE)  # test features as a tensor on device
        logits = model(X_test_t)  # forward pass on the test set
        y_proba = torch.sigmoid(logits).cpu().numpy()  # convert logits to probabilities, move to numpy
    y_pred = (y_proba >= 0.5).astype(int)  # threshold probabilities into hard class predictions

    results = load_results()  # load any previously saved metrics
    results["neural_net_mlp"] = evaluate(
        "neural_net_mlp", y_test_a, y_pred, y_proba, train_time
    )  # compute and store metrics for this model
    save_results(results)  # write updated metrics.json and summary.csv

    torch.save(model.state_dict(), MODELS_DIR / "neural_net_mlp.pt")  # save the model's learned weights
    joblib.dump(scaler, MODELS_DIR / "neural_net_mlp_scaler.joblib")  # save the fitted scaler for later inference


if __name__ == "__main__":  # only run main() when executed as a script
    main()
