def IQR(dataframe):
    #########  Outliers deletion with IQR method (Interquartile Range) "Ящик с усами".
    Q1 = dataframe.quantile(0.25)
    Q3 = dataframe.quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    mask = ~((dataframe < lower) | (dataframe > upper)).any(axis=1)
    return mask

from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class IQRClipper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        self.q1_ = X.quantile(0.25)
        self.q3_ = X.quantile(0.75)
        self.iqr_ = self.q3_ - self.q1_
        self.lower_ = self.q1_ - self.factor * self.iqr_
        self.upper_ = self.q3_ + self.factor * self.iqr_
        return self

    def transform(self, X):
        X = X.copy()
        return X.clip(self.lower_, self.upper_, axis=1)