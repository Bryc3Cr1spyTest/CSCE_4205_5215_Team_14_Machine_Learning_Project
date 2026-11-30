# 1D CNN

The CNN predicts six activities from a window of 128 readings on nine sensor channels. The script uses the same evaluator and participant folds as the Random Forest. It trains a 1D CNN with a PyTorch training loop and saves the network for the missing-channel study.

## Run it

Run from the repository root with the dependencies installed.

```bash
python -m cnn.train_cnn
```

Each run creates a folder in `results/cnn_runs/`. You can also choose a new folder with `python -m cnn.train_cnn --out results/cnn_try_1`. The included run is in `results/cnn/`.

For a fresh CPU environment, use Python 3.12. These commands use Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r cnn/requirements.txt
.\.venv\Scripts\python.exe -m cnn.train_cnn
```

## Training and results

The CNN uses two convolutional layers and max pooling to find patterns over time. It learns the mean and standard deviation of each channel from its training windows. For each of the five validation folds, three people within that fold's training set are set aside for early stopping. After that choice, a fresh CNN trains on the whole fold's training set. The final model trains on all 21 training participants for the median chosen number of epochs before scoring the nine test participants.

The saved run chose two final epochs. It got 92.49% mean validation macro-F1, 91.65% test macro-F1 and 91.48% test accuracy. On the Intel Xeon Platinum 8573C CPU with two PyTorch threads, training took 1.35 seconds and predicting all 2,947 test windows took 106 milliseconds.

| File in `results/cnn/` | Contents |
| --- | --- |
| `cnn_cv.csv`, `cnn_cv_participants.csv` | Scores on the five validation folds |
| `cnn_settings.json` | Seed, epoch choices and validation score history |
| `cnn_test.csv`, `cnn_test_participants.csv` | Held-out scores and timings |
| `cnn_test_cm.npz`, `cnn_test_predictions.csv` | The test confusion matrix and predictions in the original row order |
| `cnn_final.pt` | Model weights and fitted normalization |
| `hardware_info.json` | Hardware and library versions |

## Load the saved CNN

```python
import torch
from cnn.train_cnn import ActivityCNN, predict
from data_preparation.data_preparation import load_X_test_raw

model = ActivityCNN()
weights = torch.load("results/cnn/cnn_final.pt", map_location="cpu", weights_only=True)
model.load_state_dict(weights)
predictions = predict(model, load_X_test_raw())
```

The group repository supplies the data loaders, participant splits and evaluator.
