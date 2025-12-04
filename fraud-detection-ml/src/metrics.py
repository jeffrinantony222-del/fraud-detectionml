
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score

def evaluate(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:,1]
    roc = roc_auc_score(y_test, proba)
    ap = average_precision_score(y_test, proba)
    return {'roc_auc': roc, 'avg_precision': ap}

def plot_pr(y_test, proba, out_path='pr_curve.png'):
    precision, recall, _ = precision_recall_curve(y_test, proba)
    plt.figure(figsize=(6,4))
    plt.plot(recall, precision, label='PR curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
