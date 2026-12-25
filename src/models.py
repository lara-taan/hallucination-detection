"""Classifiers that turn features into an "unsupported" score."""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_classifier(c):
    """Build a scaler followed by a logistic regression.

    - Scaling puts all features on the same scale, so weights are comparable.
    - class_weight="balanced" makes each rare unsupported sentence count more
      (about nine times here), so the model cannot simply ignore them.
    - `c` sets the regularisation: a smaller value gives a simpler model.
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=1000),
    )


def fit_best_classifier(train_x, train_y, validation_x, validation_y, c_values):
    """Train one model per C on train; keep the best PR-AUC on validation.

    Returns (model, chosen C, {C: validation PR-AUC}).
    """
    models, pr_auc = {}, {}
    for c in c_values:
        models[c] = make_classifier(c).fit(train_x, train_y)
        scores = models[c].predict_proba(validation_x)[:, 1]
        pr_auc[c] = float(average_precision_score(validation_y, scores))
    best = max(pr_auc, key=pr_auc.get)
    return models[best], best, pr_auc
