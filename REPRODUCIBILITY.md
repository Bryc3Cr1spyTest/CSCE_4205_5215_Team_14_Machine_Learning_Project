# Reproducibility Instructions

## Environment Setup
First, setup a virtual environment with: 
```bash
python -m venv .venv
```

Then activate the venv.
```bash
# Mac/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\Activate
```

## Installing Dependencies
Then install the repository dependencies with:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Resetting the results
Delete the file and folder contents inside of the `results` folder inside the project root. 

## Optional: Rerun the splits
Also delete the `cv_splits.npz` file if you want to regenerate the seeded splits, then run:
```bash
python data_preparation/create_cv_splits.py
```

## Rerun the Models
Rerun each model sequentially from the project root.
```bash
python -m pca_knn.check_pca
python -m pca_knn.pca_knn tune
python -m pca_knn.pca_knn cv
python -m pca_knn.pca_knn test
python -m random_forests.random_forests
python -m cnn.train_cnn --out results/cnn
```