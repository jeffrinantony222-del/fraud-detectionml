
# Fraud Detection Model (Credit Card Transactions) - Jeffrin Antony

A quick, end-to-end machine learning project that builds and evaluates fraud detection models on an imbalanced dataset.

 Highlights
- Handles class imbalance (SMOTE/undersampling)
- Trains baseline and advanced models (LogReg, RandomForest, XGBoost*)
- Uses ROC-AUC and Precision-Recall metrics
- Optional Streamlit dashboard for quick demo

\* If XGBoost is unavailable, use GradientBoostingClassifier as a drop-in alternative.

Project Structure
```
fraud-detection-ml/
├── data/                     # Place downloaded dataset here
├── notebooks/                # Exploratory analysis & experiments
├── src/
│   ├── data.py               # Load & preprocess
│   ├── models.py             # Train & evaluate
│   ├── metrics.py            # Metrics & plots
│   └── main.py               # CLI entrypoint
├── app/                      # Optional Streamlit app
│   └── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Getting Started
1. Dataset: Download the Credit Card Fraud dataset (CSV) from Kaggle and place it in `data/`.
2. Create env & install:**
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run training:**
   ```bash
   python -m src.main --data data/creditcard.csv --model random_forest
   ```
4. (Optional) Run dashboard:**
   ```bash
   streamlit run app/app.py
   ```

##  CLI Options
```bash
python -m src.main --data DATA_PATH                                --model [logreg|random_forest|gbm]                                --imbalance [none|undersample|smote]                                --test_size 0.2
```

##  Metrics
- ROC-AUC
- Precision, Recall, F1
- Precision-Recall curve

##  CV Bullets 
- Built end-to-end fraud detection pipeline: preprocessing, imbalance handling, model training, and evaluation (ROC-AUC, PR curves).
- Implemented reproducible ML workflow with CLI, modular code, and optional Streamlit dashboard for stakeholder demos.

##  Requirements
See `requirements.txt`. Uses common packages: pandas, scikit-learn, imbalanced-learn, matplotlib, seaborn, streamlit (optional).
