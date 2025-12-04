
import argparse
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

from .data import load_data
from .models import get_model
from .metrics import evaluate, plot_pr

def build_pipeline(model_name, imbalance):
    steps = [('scaler', StandardScaler())]
    model = get_model(model_name)
    if hasattr(model, 'predict_proba') is False:
        # Some models lack predict_proba; handled by scikit-learn API anyway
        pass
    if imbalance == 'smote':
        steps = [('scaler', StandardScaler()), ('smote', SMOTE(random_state=42)), ('clf', model)]
    elif imbalance == 'undersample':
        steps = [('scaler', StandardScaler()), ('under', RandomUnderSampler(random_state=42)), ('clf', model)]
    else:
        steps = [('scaler', StandardScaler()), ('clf', model)]
    return Pipeline(steps)

def main(args):
    X_train, X_test, y_train, y_test = load_data(args.data)
    pipe = build_pipeline(args.model, args.imbalance)
    pipe.fit(X_train, y_train)
    print(classification_report(y_test, pipe.predict(X_test)))
    # Evaluate with PR & ROC
    try:
        from sklearn.metrics import precision_recall_curve
        proba = pipe.predict_proba(X_test)[:,1]
        scores = evaluate(pipe, X_test, y_test)
        print({k: round(v, 4) for k, v in scores.items()})
        plot_pr(y_test, proba)
    except Exception as e:
        print("Evaluation warning:", e)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--model', default='random_forest')
    parser.add_argument('--imbalance', default='smote', choices=['none','undersample','smote'])
    parser.add_argument('--test_size', type=float, default=0.2)
    args = parser.parse_args()
    main(args)
