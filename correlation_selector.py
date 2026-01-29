from scipy.stats import spearmanr
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

"""
class CorrelationSelector(BaseEstimator, TransformerMixin):
    def __init__(self, k=10, method="spearman"):
        self.k = k
        self.method = method

    def fit(self, X, y):
        # Удаляем строки с NaN
        #mask = ~np.isnan(X).any(axis=1)
        #X_clean = X[mask]
        #y_clean = y[mask]

        #corrs = []

        X = np.asarray(X)
        y = np.asarray(y).reshape(-1)

        corrs = []
        for i in range(X.shape[1]):
            mask = ~np.isnan(X[:, i]) & ~np.isnan(y)
            if mask.sum() < 3:
                corrs.append(0.0)
                continue

            if self.method == "spearman":
                r, _ = spearmanr(X[:, i], y)
            else:
                r = np.corrcoef(X[:, i], y)[0, 1]
            corrs.append(abs(r))

        self.corrs_ = np.array(corrs)
        self.selected_idx_ = np.argsort(self.corrs_)[-self.k:]
        print("Correlations: " + self.corrs_)
        print("High correlation: "+self.selected_idx_)
        return self

    def transform(self, X):
        X = np.asarray(X)
        return X[:, self.selected_idx_]
"""

class CorrelationSelector(BaseEstimator, TransformerMixin):
    def __init__(self, k=10, method="spearman", age_col="age"):
        """

        :param k: кількість найвищих кореляцій біомаркерів, що відбираються.
        :param method: метод розрахунку кореляцій
        :param age_col: колонка з віком
        """
        self.k = k
        self.method = method
        self.age_col = age_col

    def fit(self, X, y=None):
        X = X.copy()

        if self.age_col not in X.columns:
            raise ValueError("Age column missing")

        age = X[self.age_col].values
        biomarkers = X.drop(columns=[self.age_col])

        mask = ~np.isnan(biomarkers.values).any(axis=1)
        X_clean = biomarkers.values[mask]
        age_clean = age[mask]

        corrs = []
        for i in range(X_clean.shape[1]):
            if self.method == "spearman":
                r, _ = spearmanr(X_clean[:, i], age_clean)
            else:
                r = np.corrcoef(X_clean[:, i], age_clean)[0, 1]
            corrs.append(abs(r))

        selected_corrs = np.argsort(corrs)[-self.k:]
        self.selected_features_ = (
            biomarkers.columns[selected_corrs].tolist()
        )

        # Display correlations
        pd.set_option('display.max_columns', None)
        #print(biomarkers)
        print("Correlations: \n")
        for x in corrs:
            print(x)
        print("Selected corrs: " + str(selected_corrs))

        #list_correlations = []
        #for x in selected_corrs:
        #    list_correlations.append(corrs[x])
        #data = [corrs]
        #df = pd.DataFrame(data, columns=biomarkers.columns)
        #print(df)

        correlations = {}
        for x in selected_corrs:
            print("{0}: {1}".format(biomarkers.columns[x], corrs[x]))
            #correlations[biomarkers.columns[x]] = corrs[x]
        #print(correlations)

        #print(list_correlations)
        #df = pd.DataFrame(data)

        return self

    def transform(self, X):
        X = X.copy()

        # 🔑 ВОЗВРАЩАЕМ age + отобранные биомаркеры
        cols = self.selected_features_ + [self.age_col]
        return X[cols]
