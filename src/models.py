"""Catalogue et inférence à partir d'artefacts locaux de confiance."""
import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from src.preprocessing import ROOT, raw_fields


class KernelMargin(ClassifierMixin, BaseEstimator):
    """SVM à marge linéaire sur carte de Nyström pour les noyaux non linéaires."""
    degree = 2  # Valeur des artefacts sérialisés avant le paramètre de degré.
    def __init__(self, kernel="linear", C=1., gamma=.03, components=96, seed=42, degree=2):
        self.kernel, self.C, self.gamma = kernel, C, gamma
        self.components, self.seed = components, seed
        self.degree = degree

    def fit(self, X, y):
        self.map_ = None if self.kernel == "linear" else Nystroem(
            kernel=self.kernel, gamma=self.gamma, degree=self.degree,
            n_components=min(len(X), self.components), random_state=self.seed,
        ).fit(X)
        self.svm_ = LinearSVC(C=self.C, dual=False, max_iter=2500, random_state=self.seed)
        self.svm_.fit(self.project(X), y)
        self.classes_ = self.svm_.classes_
        return self

    def project(self, X):
        return X if self.map_ is None else self.map_.transform(X)

    def predict(self, X):
        return self.svm_.predict(self.project(X))

    def predict_proba(self, X):
        # Scores normalisés, sans revendication de calibration probabiliste.
        return softmax(self.svm_.decision_function(self.project(X)), axis=1)


def catalog(seed=42, optional=False):
    forest = RandomForestClassifier(n_estimators=48, min_samples_leaf=8, n_jobs=1, random_state=seed)
    extra = ExtraTreesClassifier(n_estimators=48, min_samples_leaf=8, n_jobs=1, random_state=seed)
    logistic = LogisticRegression(max_iter=400, random_state=seed)
    boost = HistGradientBoostingClassifier(max_iter=85, random_state=seed)
    vote = VotingClassifier([("linear", logistic), ("forest", forest), ("boost", boost)], voting="soft")
    models = {
        "Zero-R": (DummyClassifier(strategy="most_frequent"), []),
        "KNN": (KNeighborsClassifier(n_neighbors=21, algorithm="brute", n_jobs=1),
                {"n_neighbors": [15, 35], "weights": ["distance"]}),
        "Decision Tree": (DecisionTreeClassifier(max_depth=10, random_state=seed),
                          {"max_depth": [8, 16], "min_samples_leaf": [12]}),
        "Random Forest": (forest, {"max_features": [.5, .85], "min_samples_leaf": [8]}),
        "Naive Bayes": (GaussianNB(), {"var_smoothing": [1e-7, 1e-4, 1e-2]}),
        "SVM": (KernelMargin(seed=seed), [
            {"kernel": ["linear"], "C": [.1, 1.]},
            {"kernel": ["rbf", "poly"], "gamma": [.02, .08], "C": [.3]}]),
        "Logistic Regression": (logistic, {"C": [.1, 3.], "class_weight": [None, "balanced"]}),
        "Extra Trees": (extra, {"max_features": [.55, .9]}),
        "Gradient Boosting": (boost, {"max_leaf_nodes": [15, 41], "learning_rate": [.1]}),
        "Voting": (vote, {"weights": [(1, 2, 3), (1, 1, 4)]}),
    }
    if optional:
        from catboost import CatBoostClassifier
        from lightgbm import LGBMClassifier
        from xgboost import XGBClassifier
        models.update({
            "XGBoost": (EncodedClassifier(XGBClassifier(n_estimators=100, n_jobs=1, random_state=seed)),
                        {"estimator__max_depth": [4, 7], "estimator__learning_rate": [.08]}),
            "LightGBM": (LGBMClassifier(n_estimators=100, verbosity=-1, n_jobs=1, random_state=seed),
                         {"num_leaves": [15, 41]}),
            "CatBoost": (CatBoostClassifier(iterations=100, verbose=False, thread_count=1,
                                           allow_writing_files=False, random_seed=seed),
                         {"depth": [4, 7]}),
        })
    return models


def model_path(name):
    return ROOT / "models" / (name.lower().replace(" ", "_") + ".joblib")


def load_model(name):
    return joblib.load(model_path(name))


def predict_table(model, frame):
    X = raw_fields(frame)
    probabilities = model.predict_proba(X)
    result = pd.DataFrame(probabilities, columns=[f"P_{c}" for c in model.classes_], index=X.index)
    result.insert(0, "Prediction", np.asarray(model.classes_)[probabilities.argmax(axis=1)])
    return result


class EncodedClassifier(ClassifierMixin, BaseEstimator):
    """Adaptateur pour les estimateurs exigeant des classes entières."""
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        from sklearn.base import clone
        from sklearn.preprocessing import LabelEncoder
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        self.estimator_ = clone(self.estimator).fit(X, self.encoder_.transform(y))
        return self

    def predict(self, X):
        return self.encoder_.inverse_transform(self.estimator_.predict(X).astype(int))

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)
