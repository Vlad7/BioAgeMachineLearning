import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class DropNaNRows(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        mask = ~np.isnan(X).any(axis=1)
        X_clean = X[mask]
        if y is not None:
            y_clean = y[mask]
            return X_clean, y_clean
        return X_clean