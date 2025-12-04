
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

def get_model(name: str):
    name = name.lower()
    if name == 'logreg':
        return LogisticRegression(max_iter=1000)
    if name == 'random_forest':
        return RandomForestClassifier(n_estimators=300, random_state=42)
    if name in ('gbm','gradient_boosting'):
        return GradientBoostingClassifier(random_state=42)
    raise ValueError(f"Unknown model: {name}")
