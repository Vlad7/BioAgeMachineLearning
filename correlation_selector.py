import math

from scipy.stats import spearmanr
from scipy.stats import pearsonr
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.stats import shapiro

"""
class CorrelationSelector(BaseEstimator, TransformerMixin):
    def __init__(self, high_correlation_features=10, method="spearman"):
        self.high_correlation_features = high_correlation_features
        self.method = method

        # Удаляем строки с NaN
    def fit(self, X, y):
        #mask = ~np.isnan(X).any(axis=1)
        #X_clean = X[mask]
        #y_clean = y[mask]

        #corrs_pearson = []

        X = np.asarray(X)
        y = np.asarray(y).reshape(-1)

        corrs_pearson = []
        for i in range(X.shape[1]):
            mask = ~np.isnan(X[:, i])
             & ~np.isnan(y)
            if mask.sum() < 3:
                corrs_pearson.append(0.0)
                continue

            if self.method == "spearman":
                r, _ = spearmanr(X[:, i], y)
            else:
                r = np.corrcoef(X[:, i], y)[0, 1]
            corrs_pearson.append(abs(r))

        self.corrs_ = np.array(corrs_pearson)
        self.selected_idx_ = np.argsort(self.corrs_)[-self.high_correlation_features:]
        print("Correlations: " + self.corrs_)
        print("High correlation: "+self.selected_idx_)
        return self

    def transform(self, X):
        X = np.asarray(X)
        return X[:, self.selected_idx_]
"""

class CorrelationSelector(BaseEstimator, TransformerMixin):
    def __init__(self, high_correlation_features=None, method="spearman", age_col="age", is_complete_case=True, fold = "Simple", distribution_normality_check=False, print_correlations=True, multicolinearity_threshold=0.8, is_remove_multicolinearity=True, language="english", treshold=0.75):
        """

        :param high_correlation_features: кількість найвищих кореляцій біомаркерів, що відбираються. None, якщо всі.
        :param method: метод розрахунку кореляцій
        :param age_col: колонка з віком
        multicolinearity_threshold = 0.8 #|r| > 0.8–0.9
        :param is_complete_case -   Complete case or pairwise correlations. Complete case is a situation, when all biomarkers
                                    are available in row. So for each pair (age - biomarker) biomarker is taken into account.
                                    As a result biomarkers are comparable. If pairwise correlations original dataframe with
                                    biomarkers and dataframe with age are returned.
        """
        self.high_correlation_features = high_correlation_features
        self.method = method
        self.age_col = age_col
        self.is_complete_case = is_complete_case
        self.fold = fold
        self.distribution_normality_check = distribution_normality_check
        self.print_correlations = print_correlations
        self.multicolinearity_threshold = multicolinearity_threshold
        self.is_remove_multicolinearity = is_remove_multicolinearity
        self.language = language
        self.tresh = treshold


    def qq_plots_biomarkers(self, df, biomarker_cols):
        """Q-Q plot for distribution checking. If points lays on a streight line distribution is normal"""

        cols = 2  #Columns for biomarker graphics
        rows = math.ceil(len(biomarker_cols) / cols) # Ceil - round a number up to the nearest integer


        fig, axes  = plt.subplots(rows, cols, figsize=(4 * rows, 4 * cols))
        axes = axes.flatten()

        plt.style.use("seaborn-v0_8-whitegrid")

        for i, biomarker in enumerate(biomarker_cols):
            data = df[biomarker]

            stats.probplot(data, dist="norm", plot=axes[i])

            axes[i].set_title(biomarker, fontsize=11)
            axes[i].set_xlabel("Theoretical quantiles", fontsize=9)
            axes[i].set_ylabel(f"{biomarker} values", fontsize=9)

            axes[i].grid(True, linestyle="--", alpha=0.6)

            for line in axes[i].get_lines():
                line.set_markersize(4)  # точки
                line.set_linewidth(1.5)  # линия

        # если графиков меньше 8 — удалить лишние
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])



        plt.tight_layout()
        plt.show()

    def fit(self, X, y=None):
        X = X.copy()

        if self.age_col not in X.columns:
            raise ValueError("Age column missing")

        age = X[self.age_col].values
        biomarkers = X.drop(columns=[self.age_col])

        """Complete case or pairwise correlations. Complete case is a situation, when all biomarkers
           are available in row. So for each pair (age - biomarker) biomarker is taken into account. 
           As a result biomarkers are comparable. If pairwise correlations original dataframe with 
           biomarkers and dataframe with age are returned.
        """
        if self.is_complete_case:

            isnan_biomarkers = np.isnan(biomarkers.values)
            any_is_nan = isnan_biomarkers.any(axis=1)

            mask = ~any_is_nan
            X_clean = biomarkers[mask]          #Masked biomarkers dataframe
            age_clean = age[mask]               #Masked age dataframe
            input_dataframe_with_age = X[mask]  #Masked input dataframe with age
        else:
            X_clean = biomarkers.values         #Biomarkers dataframe
            age_clean = age                     #Age dataframe
            input_dataframe_with_age = X        #Input dataframe with age

        print("\nCORRELATION SELECTOR MODULE\n")
        print("TRAIN ROWS AFTER MASKING (FOR COMPLETE CASE OR PAIRWISE) IN FINDING CORRELATION PROCESS: {0}".format(X_clean.shape[0]))

        # Перевірка мультиколінеарності #######################################################
        # cols = list(input_dataframe_with_age.columns)
        # new_order = [cols[-1]] + cols[:-1] #Перенесення колонки вік на початок (не треба)
        # df = input_dataframe_with_age[new_order]

        # Обчислення матриці кореляції
        if self.method == 'spearman':
            corr_matrix = X_clean.corr(method='spearman')
        else:
            corr_matrix = X_clean.corr(method='pearson')

        """
        high_corr_pairs = []

        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > threshold:
                    high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j]))
        """
        #######################################################################################

        if self.print_correlations:
            # Побудова теплової карти кореляції
            plt.figure(figsize=(18, 9))
            sns.set(font_scale=1.2)
            sns.heatmap(corr_matrix, annot=True, annot_kws={"size": 10}, cmap='coolwarm', fmt=".2f", cbar=True)
            if self.language == "english":
                plt.title('Correlation Matrix')
            elif self.language == "ukrainian":
                plt.title('Кореляційна матриця')
            plt.tight_layout()
            plt.show()
            #######################################################################################

        corr_matrix = corr_matrix.abs()
        ##############################################################################
        """Checking distribution normality by Shapiro-Uilk test and Q-Q graphics"""
        if self.distribution_normality_check and self.print_correlations:
            print("\n\nDistribution normality: \n")

            # For age column #################################################################
            stats.probplot(age_clean, dist="norm", plot=plt)

            if self.language == "english":
                plt.title(self.age_col.upper(), fontsize=30)
                plt.ylabel(f"{self.age_col} sample quantiles", fontsize=25)
                plt.xlabel("Theoretical quantiles", fontsize=25)
            elif self.language == "ukrainian":
                plt.title("Вік", fontsize=30)
                plt.ylabel(f"Квантилі вікової вибірки", fontsize=25)
                plt.xlabel("Теоретичні квантилі", fontsize=25)
            plt.xticks(fontsize=25)
            plt.yticks(fontsize=25)
            plt.show()

            stat, p = shapiro(age_clean)  # Shapiro-Uilk test
            is_normal = True if p > 0.05 else False
            print(f'Column {self.age_col}, P-value: {p:.5e}, is_normal: {is_normal}')

            #################################################################################
            # Normal distribution ###########################################################
            # Параметры распределения
            # mu = 0  # Среднее значение (center) [5]
            # sigma = 1  # Стандартное отклонение (разброс) [5]
            # size = 1000  # Количество точек

            # Генерация данных
            # data1 = np.random.normal(mu, sigma, size)
            #################################################################################
            #cols = [self.age_col]
            #for c in biomarkers.columns:
            #    cols.append(c)

            # Plot biomarkers simultaneously ################################################
            #self.qq_plots_biomarkers(input_dataframe_with_age, cols)
            #################################################################################

            #Cheking distribution
            for col in X_clean.columns:
                if X_clean[col].dtype != 'object':
                    data = X_clean[col].dropna()
                    stat, p = shapiro(data)  #Shapiro-Uilk test
                    is_normal = True if p > 0.05 else False
                    stats.probplot(data, dist="norm", plot=plt) #Q-Q graphics

                    if self.language == "english":
                        plt.ylabel(f"{col} sample quantiles", fontsize=25)
                        plt.xlabel("Theoretical quantiles", fontsize=25)

                    elif self.language == "ukrainian":
                        plt.ylabel(f"{col} квантилі вибірки", fontsize=25)
                        plt.xlabel("Теоретичні квантилі", fontsize=25)

                    plt.xticks(fontsize=25)
                    plt.yticks(fontsize=25)
                    plt.title(col,  fontsize=30)
                    plt.show()
                    print(f'Column {col}, P-value: {p:.5e}, is_normal: {is_normal}')
                    
        ####################################################################################
        # Пошук кореляції з віком


        corrs_pearson = {}
        p_values_pearson = {}
        t_values_pearson = {}
        
        corrs_spearman = {}
        p_values_spearman = {}
        t_values_spearman = {}






        for i in range(X_clean.shape[1]):
            #if self.method == "spearman":
            r_s, p_value_spearman = spearmanr(X_clean.iloc[:, i], age_clean)
            #else:
            r_p, p_value_pearson = pearsonr(X_clean.iloc[:, i], age_clean)
            #corrs_pearson.append(abs(correlation_coefficient)

            corrs_pearson[X_clean.columns[i]] = r_p
            corrs_spearman[X_clean.columns[i]] = r_s

            p_values_pearson[X_clean.columns[i]] = p_value_pearson
            p_values_spearman[X_clean.columns[i]] = p_value_spearman


            n = len(X_clean.iloc[:, i])
            df = n - 2
            t_value_pearson = r_p * np.sqrt(df / (1 - r_p ** 2))
            t_value_spearman = r_s * np.sqrt(df / (1 - r_s ** 2))

            t_values_pearson[X_clean.columns[i]] = t_value_pearson
            t_values_spearman[X_clean.columns[i]] = t_value_spearman


        #correl_matrix = correlation_matrix
        #print(correl_matrix)
        #print(len(correlation_matrix))
        #print(len(correlation_matrix[0]))

        corr_with_age_abs = {}
        if self.method == "spearman":
            corr_with_age = corrs_spearman

        else:
            corr_with_age = corrs_pearson

        for key in corr_with_age.keys():
            corr_with_age_abs[key] = np.abs(corr_with_age[key])


        # Сортуємо за зв'язком з віком
        features_sorted = sorted(corr_with_age_abs.keys(), key=lambda x: corr_with_age_abs[x], reverse=True)

        # Remove biomarkers with hight correlation between them
        if self.is_remove_multicolinearity:
            # Жадібний алгоритм

            selected = []

            for feature in features_sorted:
                keep = True
                for sel in selected:
                    if abs(corr_matrix.loc[feature, sel]) > self.multicolinearity_threshold:         # Selecting hight correlations #######################################################

                        keep = False
                        break
                if keep:
                    selected.append(feature)
            if self.high_correlation_features == None:
                self.selected_features_ = selected
            elif isinstance(self.high_correlation_features, int) and self.high_correlation_features != None:
                self.selected_features_ = selected[:self.high_correlation_features]
            else:
                filtered = []
                for feature in set(self.high_correlation_features):
                    if feature in selected:
                        filtered.append(feature)
                self.selected_features_ = filtered


        else:

            if self.high_correlation_features == None:
                self.selected_features_ = features_sorted
            elif isinstance(self.high_correlation_features, int) and self.high_correlation_features != None:
                self.selected_features_ = features_sorted[:self.high_correlation_features]
            else:
                filtered = []
                for feature in set(self.high_correlation_features):
                    if feature in features_sorted:
                        filtered.append(feature)
                self.selected_features_ = filtered




        #for i in len(corr_matrix):
        #    for j in len(corr_matrix[0]):
        #        print("{0}, {1}".format(i,j))



        #selected_corrs = np.argsort(corr_with_age)[-self.high_correlation_features:]

        #self.selected_features_ = (
        #    biomarkers.columns[selected_corrs].tolist()
        #)

        if self.print_correlations:
            print("\nAll correlations with age: \n")
            for feature in features_sorted:
                print("{0}: {1}".format(feature, corr_with_age[feature]))

            if self.is_remove_multicolinearity:
                print("\n\nAfter multicolinearity removing correlations with age: \n")
                for feature in selected:
                    print("{0}: {1}".format(feature, corr_with_age[feature]))

            print("\nSelected corrs_{0}: \n".format(self.method) + str(self.selected_features_))

            for x in self.selected_features_:
                print("{0}: {1}".format(x, corr_with_age[x]))


        # Display correlations
        pd.set_option('display.max_columns', None)
        #print(biomarkers)
        if self.print_correlations:

            print("\nCorrelations: \n")
        p_value_round_digit = 300

        """Creating dictionary for table with correlation and information about it"""
        self.results = {}

        for i, biomarker_name in enumerate(corr_with_age.keys()):
            # Print information
            if self.print_correlations:
                print("{0}: pearson {1}; p-value: {2}; t-statistics: {3}; spearman {4}; p-value: {5}; "
                  "t-statistics: {6}".format(biomarker_name, round(corrs_pearson[biomarker_name], 3),
                                             round(p_values_pearson[biomarker_name], p_value_round_digit),
                                             round(t_values_pearson[biomarker_name],4), round(corrs_spearman[biomarker_name], 3),
                                             round(p_values_spearman[biomarker_name], p_value_round_digit),
                                             round(t_values_spearman[biomarker_name],4)))

            pearson_p = f"{p_values_pearson[biomarker_name]:.5e}"
            spearman_p = f"{p_values_spearman[biomarker_name]:.5e}"

            self.results[biomarker_name] = {
            "Biomarker": biomarker_name,
            "Validation": self.fold,
            "Pearson_r": round(corrs_pearson[biomarker_name], 3),
            "Pearson_p": pearson_p,
            "Pearson_t": round(t_values_pearson[biomarker_name],4),
            "Spearman_r": round(corrs_spearman[biomarker_name], 3),
            "Spearman_p": spearman_p,
            "Spearman_t": round(t_values_spearman[biomarker_name],4),
            "Pearson_p_ratio": round(p_values_pearson[biomarker_name], p_value_round_digit),
            "Spearman_p_ratio": round(p_values_spearman[biomarker_name], p_value_round_digit)
            }



        #list_correlations = []
        #for x in selected_corrs:
        #    list_correlations.append(corrs_pearson[x])
        #data = [corrs_pearson]
        #df = pd.DataFrame(data, columns=biomarkers.columns)
        #print(df)

        correlations = {}

            #correlations[biomarkers.columns[x]] = corrs_pearson[x]
        #print(correlations)

        #print(list_correlations)
        #df = pd.DataFrame(data)

        return self

    def transform(self, X):
        X = X.copy()

        # 🔑 ВОЗВРАЩАЕМ age + отобранные биомаркеры
        cols = self.selected_features_ + [self.age_col]

        X = X[cols] #Міняються місцями стовпці, хоча і співпадають train та test

        X = X.dropna(subset=self.selected_features_, thresh=math.ceil(self.tresh*len(self.selected_features_)))  #  Используется в pandas для удаления строк из DataFrame,


        return X

    def get_correlation_dictionary(self):
        return self.results
    def get_correlations(self):
        return self.selected_features_