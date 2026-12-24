# Classification and regression with PyTorch

Two Jupyter notebooks show how a feedforward neural network changes when the goal shifts from choosing a fruit variety to predicting a power plant’s electrical output.

| Notebook | Inputs and target | Network | Saved results |
| --- | --- | --- | --- |
| [Date fruit classification](ANN_Classification.ipynb) | 34 measurements → 7 varieties | 34 → 64 → 64 → 7 | 93.89% accuracy on 180 test samples |
| [Power plant regression](ANN_Regression.ipynb) | 4 operating conditions → electrical output | 4 → 6 → 6 → 1 | MSE 17.82, R² 0.938 |

These numbers come from the saved notebook outputs. Training runs can vary because PyTorch initialization and batch order are unseeded. The regression notebook selects its checkpoint using the same split it evaluates, so its scores are validation results. Use a separate test set for an independent estimate.

## Run locally

Clone the repository and install the packages in a virtual environment.

```bash
git clone https://github.com/utkarsh6419/ANN-DateFruit.git
cd ANN-DateFruit
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

### Classify date fruits

Open [ANN_Classification.ipynb](ANN_Classification.ipynb) and run the cells in order. The included [CSV](DateFruit_Dataset.csv) contains 898 samples. The notebook encodes the `Class` labels, trains with cross-entropy loss, and picks the highest-scoring class for each sample.

### Predict power output

Run the following command once from the repository directory with the environment active. It requires internet access.

```bash
python prepare_powerplant.py
```

The [script](prepare_powerplant.py) downloads 9,568 records from UCI and writes `powerplant_data.csv` beside the notebooks. It preserves any existing file. If you have the original CSV, place it there instead. Row order can affect which records land in each split.

Open [ANN_Regression.ipynb](ANN_Regression.ipynb) and run the cells in order. Temperature, exhaust vacuum, ambient pressure and relative humidity are used to predict electrical output (`PE`). Training saves the best checkpoint as `best_model.pt` and plots training and validation loss.

## Training details

Both notebooks use an 80/20 split with `random_state=42`, fit the standard scaler on training data only, and train for 100 epochs with Adam, ReLU activations and batches of 32. Both run on CPU.

## Regression data credit

Tfekci, P. & Kaya, H. (2014). [Combined Cycle Power Plant](https://doi.org/10.24432/C5002N). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The preparation script exports the source columns to CSV without an index.
