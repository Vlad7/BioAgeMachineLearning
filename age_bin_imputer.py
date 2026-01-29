import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class AgeBinImputer(BaseEstimator, TransformerMixin):
    #def __init__(self, age_col="age", features=None, bin_width=5):
    def __init__(self, age_col="age", bin_width=5):
        """

        :param age_col: column name with age
        :param bin_width:
        """
        self.age_col = age_col
        #self.features = features
        self.bin_width = bin_width

        self.bins_ = None
        self.bin_centers_ = None
        self.bin_means_ = None
        self.global_means_ = None




    def fit(self, X, y=None):
        df = X.copy()

        # Only features without age
        features = df.columns.drop(self.age_col)
        self.features_ = list(features)

        age_min = int(df[self.age_col].min())
        age_max = int(df[self.age_col].max())

        # Age bins
        self.bins_ = np.arange(
            age_min,
            age_max + self.bin_width,
            self.bin_width
        )

        df["age_bin"] = pd.cut(
            df[self.age_col],
            bins=self.bins_,
            include_lowest=True
        )

        # mean по бінах
        self.bin_means_ = (
            df
            .groupby("age_bin", observed=True)[self.features_]
            .mean()
        )

        # глобальні середні (train)
        self.global_means_ = df[self.features_].mean()

        # центри бінів для nearest
        self.bin_centers_ = {
            interval: (interval.left + interval.right) / 2
            for interval in self.bin_means_.index
        }

        return self

    def _nearest_bin(self, age_bin):
        if pd.isna(age_bin):
            # Може бути, коли вікові нижній і верхній віковий діапазони не покривають вік, тоді бін не визначається
            return None
        center = (age_bin.left + age_bin.right) / 2
        return min(
            self.bin_centers_,
            key=lambda b: abs(self.bin_centers_[b] - center)
        )

    def safe_nearest(self, b):
        nb = self._nearest_bin(b)
        return self.bin_means_.loc[nb, self.col] if nb in self.bin_means_.index else np.nan

    def transform(self, X):
        """Викликається навість при fit в pipeline"""
        df = X.copy()

        df["age_bin"] = pd.cut(
            df[self.age_col],
            bins=self.bins_,
            include_lowest=True
        )

        for col in self.features_:
            values = df[col]

            # 1️⃣ пряме мапування
            mapped = df["age_bin"].map(self.bin_means_[col])  # age_bin_i → bin_means_[col][age_bin_i]
            mapped = mapped.astype(float)

            # 2️⃣ nearest bin fallback
            missing_mask = mapped.isna()    # Missing values only when ind df age_bin is nan
                                            # or when in means not bin


            if missing_mask.any():
                """
                nearest_vals = df.loc[missing_mask, "age_bin"].apply(
                    lambda b: ( # b — одне значення age_bin (зазвичай pd.Interval)
                        self.bin_means_.loc[self._nearest_bin(b), col]
                        if self._nearest_bin(b) in self.bin_means_.index #The dataframe.index attribute in the pandas
                                                                         # library returns the row labels of the DataFrame as a pandas.Index object.
                        else np.nan
                    )
                )"""

                self.col = col
                dataframe = df.loc[missing_mask, "age_bin"]

                nearest_vals = []

                for _, row in dataframe.items():
                    val = self.safe_nearest(row)
                    nearest_vals.append(val)

                nearest_vals = np.array(nearest_vals)
                #nearest_vals = df.loc[missing_mask, "age_bin"].apply(self.safe_nearest)

                mapped.loc[missing_mask] = nearest_vals



            # 3️⃣ global mean fallback
            mapped = mapped.fillna(self.global_means_[col])

            df[col] = values.fillna(mapped)

        df.drop(columns="age_bin", inplace=True)
        return df

    #def fit_transform(self, df):
       # return self.fit(df).transform(df)
