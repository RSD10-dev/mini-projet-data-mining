"""Espaces de recherche V3, séparés de la définition des modèles."""
from scipy.stats import loguniform

SPACES = {
    "KNN": (8, {"n_neighbors": [9, 15, 21, 35, 51, 75], "weights": ["uniform", "distance"], "p": [1, 2]}),
    "Decision Tree": (12, {"criterion": ["gini", "entropy"], "max_depth": [6, 10, 15, 22, None],
                           "min_samples_leaf": [4, 12, 24, 48], "ccp_alpha": [0., .00015, .0005]}),
    "Random Forest": (8, {"n_estimators": [36, 48, 64], "max_features": [.35, .55, .8],
                           "min_samples_leaf": [4, 8, 16, 24], "max_depth": [14, 23, None],
                           "class_weight": [None, "balanced_subsample"]}),
    "Naive Bayes": (0, {"var_smoothing": [1e-10, 1e-8, 1e-6, 1e-4, .003, .01, .04, .12]}),
    "SVM": (8, [{"kernel": ["linear"], "C": loguniform(.001, 2.)},
                {"kernel": ["rbf", "poly"], "gamma": loguniform(.004, .14), "C": loguniform(.02, 2.),
                 "components": [64, 96, 128]}]),
    "Logistic Regression": (8, {"C": loguniform(.001, 20.), "class_weight": [None, "balanced"]}),
    "Extra Trees": (8, {"n_estimators": [36, 48, 64], "max_features": [.4, .65, .9],
                        "min_samples_leaf": [4, 8, 16], "max_depth": [16, 25, None],
                        "class_weight": [None, "balanced"]}),
    "Gradient Boosting": (8, {"max_iter": [65, 85, 120], "max_leaf_nodes": [12, 23, 41, 60],
                              "learning_rate": [.045, .08, .12], "l2_regularization": [0., 1., 4.],
                              "min_samples_leaf": [12, 26, 45]}),
    "Voting": (6, {"weights": [(1, 1, 1), (1, 2, 3), (1, 1, 4), (0, 2, 3), (2, 1, 3), (1, 4, 2)]}),
    "XGBoost": (8, {"estimator__max_depth": [3, 5, 7, 9], "estimator__learning_rate": [.04, .08, .13],
                     "estimator__min_child_weight": [1, 5, 12], "estimator__subsample": [.75, .9, 1.],
                     "estimator__colsample_bytree": [.65, .85, 1.]}),
    "LightGBM": (10, {"num_leaves": [12, 23, 41, 63], "learning_rate": [.035, .07, .12],
                      "n_estimators": [80, 120, 170], "min_child_samples": [15, 35, 70],
                      "reg_lambda": [0., 1., 5.], "colsample_bytree": [.65, .8, 1.]}),
    "CatBoost": (8, {"depth": [4, 5, 6, 7, 8], "learning_rate": [.04, .08, .14],
                      "l2_leaf_reg": [1., 3., 8.], "iterations": [80, 120, 160]})
}


def fitted_voters(estimators, x, y):
    from sklearn.ensemble import VotingClassifier
    return VotingClassifier(estimators, voting="soft").fit(x, y)


from sklearn.base import BaseEstimator, ClassifierMixin


class WeightedVoting(ClassifierMixin, BaseEstimator):
    """Réutilise exactement les mêmes électeurs lorsque seuls les poids changent."""
    def __init__(self, estimators, weights=None, cache=None):
        self.estimators, self.weights, self.cache = estimators, weights, cache

    def fit(self, x, y):
        fit = self.cache.cache(fitted_voters) if self.cache else fitted_voters
        self.voters_ = fit(self.estimators, x, y)
        self.classes_ = self.voters_.classes_
        return self

    def predict_proba(self, x):
        import numpy as np
        return np.average([item.predict_proba(x) for item in self.voters_.estimators_],
                          axis=0, weights=self.weights)

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]
