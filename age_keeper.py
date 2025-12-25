from sklearn.base import BaseEstimator, TransformerMixin

class AgeKeeper(BaseEstimator, TransformerMixin):
    def __init__(self, age_col="age"):
        self.age_col = age_col

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if self.age_col not in X.columns:
            raise ValueError("Age column missing")

        self._age = X[self.age_col].values
        return X.drop(columns=[self.age_col])

    def get_age(self):
        return self._age
