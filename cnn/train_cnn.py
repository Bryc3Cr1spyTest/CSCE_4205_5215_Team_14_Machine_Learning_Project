import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits
from torch import nn

from data_preparation.data_preparation import PROJECT_ROOT, load_subject_test, load_y_test
from evaluation.evaluator import (
    Evaluator,
    make_model_fn,
    save_confusion_matrices,
    save_hardware_info,
    save_participant_results,
    save_results,
)

SEED = 14
BATCH_SIZE = 128
LEARNING_RATE = 0.002
MAX_EPOCHS = 14
PATIENCE = 3
THREADS = 2


class ActivityCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("channel_mean", torch.zeros(1, 9, 1))
        self.register_buffer("channel_sd", torch.ones(1, 9, 1))
        self.features = nn.Sequential(
            nn.Conv1d(9, 24, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 48, kernel_size=5, padding=2),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(2),
        )
        self.head = nn.Linear(96, 6)

    def forward(self, x):
        x = (x - self.channel_mean) / self.channel_sd
        return self.head(self.features(x).flatten(1))


def as_tensor(windows):
    # Conv1d expects windows, channels, time.
    windows = np.asarray(windows, dtype=np.float32).transpose(0, 2, 1)
    return torch.from_numpy(np.ascontiguousarray(windows))


@torch.inference_mode()
def predict_tensor(model, windows):
    model.eval()
    predictions = [model(batch).argmax(dim=1) for batch in windows.split(256)]
    return torch.cat(predictions).numpy()


def predict(model, windows):
    return predict_tensor(model, as_tensor(windows))


def fit_network(windows, labels, epochs, validation=None):
    torch.manual_seed(SEED)
    model = ActivityCNN()
    train_x = as_tensor(windows)
    train_y = torch.as_tensor(labels, dtype=torch.long)
    model.channel_mean.copy_(train_x.mean(dim=(0, 2), keepdim=True))
    channel_sd = train_x.std(dim=(0, 2), unbiased=False, keepdim=True)
    model.channel_sd.copy_(channel_sd.clamp_min(1e-6))

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    shuffle = torch.Generator().manual_seed(SEED)
    history = []
    best_epoch = 0
    best_score = -1.0
    if validation is not None:
        val_x, val_y = as_tensor(validation[0]), validation[1]

    for epoch in range(1, epochs + 1):
        model.train()
        rows = torch.randperm(len(train_y), generator=shuffle)
        for batch in rows.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()

        if validation is not None:
            predicted = predict_tensor(model, val_x)
            score = float(f1_score(val_y, predicted, labels=range(6),
                                   average="macro", zero_division=0))
            history.append(score)
            if score > best_score:
                best_epoch = epoch
                best_score = score
            if epoch - best_epoch >= PATIENCE:
                break

    model.eval()
    return model, best_epoch, history


def run_cnn(out):
    evaluator = Evaluator("raw")
    evaluator.X_train = evaluator.X_train.astype(np.float32)
    fold_settings = []

    def train_fold(windows, labels, subjects):
        splitter = GroupShuffleSplit(n_splits=1, test_size=3, random_state=SEED)
        train_rows, val_rows = next(splitter.split(windows, labels, groups=subjects))
        _, epochs, history = fit_network(
            windows[train_rows],
            labels[train_rows],
            MAX_EPOCHS,
            validation=(windows[val_rows], labels[val_rows]),
        )
        fold_settings.append({
            "fold": len(fold_settings),
            "best_epoch": epochs,
            "inner_validation_subjects": np.unique(subjects[val_rows]).tolist(),
            "inner_macro_f1_by_epoch": history,
        })
        print(f"Fold {len(fold_settings)} selected epoch {epochs}", flush=True)
        model, _, _ = fit_network(windows, labels, epochs)
        return model

    cv = evaluator.evaluate_cv(make_model_fn(train_fold, predict), "cnn")
    for row, fold in zip(cv["rows"], fold_settings, strict=True):
        row["epochs"] = fold["best_epoch"]
    final_epochs = int(np.median([fold["best_epoch"] for fold in fold_settings]))
    settings = {
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "final_epochs": final_epochs,
        "cv_folds": fold_settings,
    }
    folder = str(out)
    save_results(cv, folder, "cnn_cv.csv", seed=SEED)
    save_participant_results(cv, folder, "cnn_cv_participants.csv")
    (out / "cnn_settings.json").write_text(json.dumps(settings, indent=2) + "\n",
                                           encoding="utf-8")

    final_model = None
    test_predictions = None

    def train_final(windows, labels):
        nonlocal final_model
        final_model, _, _ = fit_network(windows, labels, final_epochs)
        return final_model

    def predict_test(model, windows):
        nonlocal test_predictions
        test_predictions = predict(model, windows)
        return test_predictions

    test = evaluator.evaluate_test(make_model_fn(train_final, predict_test), "cnn")
    summary = test["rows"][0]
    summary["epochs"] = final_epochs
    save_results(test, folder, "cnn_test.csv", seed=SEED)
    save_participant_results(test, folder, "cnn_test_participants.csv")
    save_confusion_matrices(test, folder, "cnn_test_cm.npz")
    torch.save(final_model.state_dict(), out / "cnn_final.pt")

    pd.DataFrame({
        "row": np.arange(len(test_predictions)),
        "participant": load_subject_test(),
        "true_id": load_y_test(),
        "predicted_id": test_predictions,
    }).to_csv(out / "cnn_test_predictions.csv", index=False)

    save_hardware_info(folder, "hardware_info.json")
    hardware_file = out / "hardware_info.json"
    hardware = json.loads(hardware_file.read_text(encoding="utf-8"))
    hardware.update(
        device="cpu", torch_threads=THREADS, numpy_version=np.__version__,
        pandas_version=pd.__version__, sklearn_version=sklearn.__version__,
    )
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                hardware["cpu_model"] = line.split(":", 1)[1].strip()
                break
    hardware_file.write_text(json.dumps(hardware, indent=2) + "\n", encoding="utf-8")

    mean_cv = np.mean([row["macro_f1"] for row in cv["rows"]])
    print(f"Mean validation macro-F1: {mean_cv:.2%}")
    print(f"Test macro-F1: {summary['macro_f1']:.2%}")
    print(f"Test accuracy: {summary['accuracy']:.2%}")
    print(f"Saved results to {out}")


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the 1D CNN.")
    parser.add_argument("--out", type=Path, help="New folder for the results.")
    args = parser.parse_args()

    if args.out is None:
        runs = PROJECT_ROOT / "results" / "cnn_runs"
        runs.mkdir(parents=True, exist_ok=True)
        out = Path(mkdtemp(prefix="run_", dir=runs))
    else:
        out = PROJECT_ROOT / args.out
        try:
            out.mkdir(parents=True)
        except FileExistsError:
            parser.error("--out must point to a new folder. Omit it to create a new run folder.")

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=THREADS):
        run_cnn(out)


if __name__ == "__main__":
    main()
