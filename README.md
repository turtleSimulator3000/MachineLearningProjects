# Machine Learning Practice Project

This repository contains two small Python projects for learning and experimenting with common machine learning techniques:

- `ConfusedKNN.py` — a k-nearest neighbors (k-NN) classifier with confusion-matrix evaluation
- `UltraLinReg.py` — a multiple linear regression model using the normal equation approach

## Project Overview

### 1. ConfusedKNN.py
This script reads a CSV dataset, performs 5-fold validation, and evaluates a k-NN classifier for a categorical target column.

It:
- loads a dataset from the `Data/` folder
- splits the data into folds
- runs k-NN classification for several k values
- computes accuracy, precision, recall, and F1-style metrics
- prints the confusion matrix and summary statistics

Typical usage:

```bash
python ConfusedKNN.py
```

The script will prompt for a filename such as:

```text
What is the file name?
```

It expects a CSV file located under the `Data/` directory, with the target class column in the third column (or otherwise structured for the script's current logic).

### 2. UltraLinReg.py
This script fits a multiple linear regression model to a dataset using matrix algebra.

It:
- reads a CSV file
- asks for the dependent variable column name
- uses all other columns as predictors
- builds the design matrix
- computes coefficients with the normal equation
- prints the model coefficients and mean squared error (MSE)

Typical usage:

```bash
python UltraLinReg.py
```

The script will prompt for:
- the CSV filename in `Data/`
- the dependent variable column name

## Requirements

Install the required Python packages:

```bash
pip install numpy pandas matplotlib
```

## Dataset Expectations

The scripts expect CSV files with:
- a header row
- numeric feature columns
- a target/class column for classification or regression

A typical folder structure is:

```text
MachineLearningProjects/
├── ConfusedKNN.py
├── UltraLinReg.py
├── README.md
├── Data/
│   ├── dataset.csv
│   └── ...
└── ...
```

## Notes

- These scripts are educational and intentionally simple.
- They are designed to demonstrate core ML logic rather than production-ready implementations.
- The KNN script includes hardcoded evaluation logic, and the file names and column assumptions are interactive prompts.

## Example Workflow

1. Place a CSV file into the `Data/` directory.
2. Run:

```bash
python UltraLinReg.py
```

or

```bash
python ConfusedKNN.py
```

3. Enter the prompted filename and column information.
4. Review the printed model metrics or classification results.

## License

This project is provided as a learning exercise and is not currently associated with a formal license.
