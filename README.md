# Titanic Decision Tree Analysis

This project trains and evaluates decision tree classifiers on a Titanic dataset for the L5 assignment.

## Contents

- `l5/l5.py` - main Python script for loading data, training models, running noisy-label experiments, and saving plots/models.
- `l5/Titanic.csv` - dataset used by the script.
- `l5/answers.json` - assignment answers and recorded experiment results.
- `l5/plots/` - generated visualizations.
- `l5/saved_models/` - saved trained model files.
- `l5/l5.pdf` - assignment document.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python l5/l5.py
```

The script writes generated plots to `l5/plots/` and trained models to `l5/saved_models/`.
