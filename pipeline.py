import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class Preprocessing(BaseEstimator, TransformerMixin):
    OHE_COLS = ["marital_status", "department", "job_role", "work_mode"]

    order = {
        "High School": 0,
        "Bachelors": 1,
        "Masters": 2,
        "PhD": 3,
    }

    def __init__(self):
        pass

    def _prepare(self, X):
        X = X.copy()
        X["is_male"] = (X["gender"] == "Male").astype(int)
        X["uses_ai_tools_at_work"] = X["uses_ai_tools_at_work"].astype(int)
        X["education_encoded"] = X["education_level"].map(self.order)

        X = X.drop(columns=["id", "gender", "education_level"], errors="ignore")
        X = pd.get_dummies(X, drop_first=True, columns=self.OHE_COLS, dtype=int)

        return X

    def transform(self, X, y=None):
        X_ = self._prepare(X)
        return X_.reindex(columns=self.columns_, fill_value=0)

    def fit(self, X, y=None):
        self.columns_ = self._prepare(X).columns
        return self