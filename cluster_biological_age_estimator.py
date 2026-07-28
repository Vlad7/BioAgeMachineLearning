from collections import defaultdict
import sys

from numpy.ma.core import argmin

import cluster_analysis as ca
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans
from sklearn.preprocessing import StandardScaler    #Standardize features by removing the mean and scaling to unit variance.

#import webcolors as wc
import skfuzzy as fuzz

from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.distance import cdist
import clustering_interfaces as ci
import features
import features as ft
import sys
from enum import Enum
from abc import ABC, abstractmethod

import scaler as sc
import plot_complex as pc
import features_determinator as fd
import dataset_info as ie

from sklearn import datasets
from scipy.spatial import distance
from scipy.stats import pearsonr
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler    #Standardize features by removing the mean and scaling to unit variance.
from sklearn.decomposition import PCA
import copy

from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
import features as gf
import cases as cs
import pre_processed_dataset_loader as ppdl
import clustering_interfaces as ci
import enum as e
from sklearn.metrics import r2_score
import dataset_splitter as ds
import dataset_info as di
import fill_empty as fe
from plot_complex import VisualizerType
from scipy.stats import shapiro
import scipy.stats as stats
from sklearn.utils.class_weight import compute_sample_weight
import outliers_processing as op

class MachineLearningType(e.Enum):
    k_means_clustering = 1
    c_means_clustering = 2
    mst_clustering = 3
    agglomerative = 4
    nearest_vector = 5
    gmdh = 6
    only_correlation_info = 7
    mean_by_age_groups_with_bottleneck = 8




import fold as f
import age_bin_imputer as abi
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import drop_columns as dc

from sklearn.model_selection import cross_val_score
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import age_keeper as ak
import correlation_selector as cors

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
import networkx as nx

from scipy.spatial.distance import pdist, squareform
import t_sne as tsne



import rpy2.robjects as robjects
from rpy2.robjects.packages import importr
from rpy2.robjects import pandas2ri, conversion
from rpy2.robjects.conversion import localconverter
from rpy2.robjects import default_converter

import shap

class BaseClusterBiologicalAgeEstimator:

    def __init__ (self):
        """Constructor.
            input:
                folds - dictionary with fold number as key and dictionary as value.
                        For that dictionary there are 'train_data', 'test_data', 'train_ages',
                        'test_ages' as keys (from fold.py) and values as dataframes"""

        #self.folds = folds #Даний словник в подальшій роботі доповнюється іншими ключами
                           #з fold.py.
        #self.validation = validation

        """
        #self.folds = []
        #self.scaled_folds = []
        #self.folds_centers = []
        #self.folds_membership = []
        #self.folds_clusters_bio_age =
        train_df = fold[f.Fold.train_data]
        train_ages = fold[f.Fold.train_ages]

        train_ages_df = pd.concat([train_ages, train_df], axis=1)

        val_df = fold[f.Fold.test_data]
        val_ages = fold[f.Fold.test_ages]

        val_ages_df = pd.concat([val_ages, val_df], axis=1)

        NUMERIC_COLS = train_df.columns.tolist()
        # 1. імпутація (FIT на train)
        imputer = abi.AgeBinImputer(bin_width=5, features=NUMERIC_COLS)
        train_ages_df_imputed = imputer.fit_transform(train_ages_df)
        val_ages_df_imputed = imputer.transform(val_ages_df)
        """



        # 1. Валидация
        # ClAnalysisMale.minimal_spanning_tree_clustering()
    """
    def _scale_data(self):
        #Scaling

        self.scaler = StandardScaler()

        for fold in self.folds.keys():

            # self.train_data_scaled = self.scaler.fit_transform(self.train_data.values)
            # self.test_data_scaled = self.scaler.transform(self.test_data.values)
            train_data_scaled = self.scaler.fit_transform(self.folds[fold][f.Fold.train_data])
            test_data_scaled = self.scaler.transform(self.folds[fold][f.Fold.test_data])

            self.folds[fold][f.Fold.train_data_scaled] = train_data_scaled
            self.folds[fold][f.Fold.test_data_scaled] = test_data_scaled
    """





    def _process(self):

        #maes = []
        #correlations = []
        #r2_scores_list = []

        if self.validation == ds.Validation.simple:
            pass
        else:
            clusters_number = self.clusters_number_input()


        for fold_key in self.folds.keys():
            #pca = pca_complex.plot_pca(self.folds[fold_key][f.Fold.train_data_scaled], None)

            if self.validation == ds.Validation.simple:
                clusters_number = self.clusters_number_input()

            else:
                pass

            # 3. кластеризация и предсказания
            # 3. Обучение выбранной кластеризацией
            # old self._train_clustering_model()
            centers, u, clusters_bio_age = (
                self._train_model(self.folds[fold_key][f.Fold.train_data_scaled],
                                  self.folds[fold_key][f.Fold.train_ages] ,clusters_number))  # self.train_data_scaled)

            self.folds[fold_key][f.Fold.centers] = centers
            self.folds[fold_key][f.Fold.u] = u
            self.folds[fold_key][f.Fold.clusters_biological_age] = clusters_bio_age

            # 4. оценка
            r2, mae, mse, corr, preds = self._evaluate(self.folds[fold_key][f.Fold.test_data_scaled],self.folds[fold_key][f.Fold.test_ages],
                                                       self.folds[fold_key][f.Fold.clusters_biological_age], self.folds[fold_key][f.Fold.centers])

            self.folds[fold_key][f.Fold.r2] = r2
            self.folds[fold_key][f.Fold.mae] = mae
            self.folds[fold_key][f.Fold.mse] = mse
            self.folds[fold_key][f.Fold.correlation] = corr
            self.folds[fold_key][f.Fold.predicts] = preds

            preds = np.array(preds)

            # X_train, X_test = X[train_idx], X[test_idx]
            # y_train, y_test = ages[train_idx], ages[test_idx]

            # --- 1. Тренуємо кластеризацію ---
            # centers, u = fuzzy_c_means_fit(X_train, C=C, m=m)

            # --- 2. Обчислюємо біологічний вік кожного кластера ---
            # cluster_ages = clusters_bio_age_c_means(y_train, u, m=m)

            # --- 3. Прогнозуємо вік на тесті ---
            # preds = []
            # for x in X_test:
            #    preds.append(predict_age_for_sample(x, cluster_ages, centers, m=m))
            # preds = np.array(preds)

            # --- 4. Метрики ---
            # mae = np.mean(np.abs(preds - y_test))
            maes.append(mae)

            # corr = np.corrcoef(preds, y_test)[0, 1]
            correlations.append(corr)

            # r2 = r2_score(y_test, preds)
            r2_scores_list.append(r2)

        print("MAE по фолдам:", maes)
        print("Середній MAE:", np.mean(maes))
        print("Середня кореляція:", np.mean(correlations))
        print("Середній R2:", np.mean(r2_scores_list))



        """
    def scale(self, data):
        # Scaling

        std_scaler = StandardScaler()
        #elf.train_data_selected_features_set_scaled = std_scaler.fit_transform(
        #    self.train_data_selected_features.values)
        scaled = std_scaler.fit_transform(data)
        return scaled
    """

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def compute_cluster_ages(self, train_ages):
        raise NotImplementedError


    def plot_age_vs_residuals(self, test_ages, residuals, language):
        plt.scatter(test_ages, residuals)

        plt.axhline(0)



        if language == "english":
            plt.xlabel("Chronological age")
            plt.ylabel("Residuals")
            plt.title("Residuals across chronological age")
        elif language == "ukrainian":
            plt.xlabel("Хронологічний вік")
            plt.ylabel("Залишки")
            plt.title("Залишки vs. хронологічний вік")

        plt.show()

    def plot_midle_age_of_bin_vs_MAE(self, age_centers, MAEs, language):
        fig, ax = plt.subplots()

        ax.plot(age_centers, MAEs, marker='o')

        if language=="english":
            ax.set_xlabel("Age")
            ax.set_ylabel("MAE")
            ax.set_title("MAE across age bins")
        elif language=="ukrainian":
            ax.set_xlabel("Вік")
            ax.set_ylabel("MAE")
            ax.set_title("MAE за віковими групами")
        ax.set_xlim([age_centers.min() - 5, age_centers.max() + 5])
        ax.set_ylim([0, MAEs.max() + 1])



        ax.grid(True)

        plt.show()

    def plot_chronological_vs_predicted_age(self, y_test, prediction, correlation, plot_name, x_label, y_label):

        plt.style.use('ggplot')

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.scatter(y_test, prediction, color='k', edgecolor='k', facecolor='grey', alpha=0.7)
        ax.plot(y_test, y_test, color='r', linestyle='--', linewidth=2)

        if plot_name != '':
            ax.set_title(str(plot_name) + f' (кореляція = {correlation:.2f})', fontsize=14)
        else:
            ax.set_title(f"Кореляція між хронологічним та біологічним віком (кореляція = {correlation:.2f})")

        if x_label != '':
            ax.set_xlabel(x_label, fontsize=10)
        else:
            ax.set_xlabel('Реальний вік', fontsize=10)

        if y_label != '':
            ax.set_ylabel(y_label, fontsize=10)
        else:
            ax.set_ylabel('Прогнозований вік', fontsize=10)

        plt.tight_layout()
        plt.show()
    def evaluate_on_test(self, predictions, test_ages, language, machine_learning_name, return_preds=False):
        """
        Посчитать MAE на тестовой выборке.
        test_X: array-like shape (N_test, F)
        test_ages: array-like shape (N_test,)
        cluster_ages: array-like shape (C,)
        Возвращает: MAE (и опционально список предсказаний)
        """

        """
        MAE = 0
        for index in range(len(self.test_data_scaled)):
            age = self.biol_age(self.test_data_scaled[index], clusters_bio_age_dict, centers)
            age_target = self.test_ages[index]
            MAE += abs(age - age_target)
            print(age)

        MAE = MAE / len(self.test_data_scaled)
        print(MAE)
        """
        # self.test_ages = self.test_ages.reset_index(drop=True)

        #test_X = np.asarray(test_X)
        #test_ages = np.asarray(test_ages).reshape(-1)
        #if test_X.shape[0] != test_ages.shape[0]:
        #    raise ValueError("test_X and test_ages must have same first dimension")

        preds = predictions
        #for x in test_X:
        #    preds.append(self.biol_age(x, cluster_ages, centers))
        preds = np.array(preds, dtype=float)
        # можно игнорировать nan или выбрасывать
        mask = ~np.isnan(preds)
        if not np.any(mask):
            raise ValueError("All predictions are NaN")

        errors = np.abs(preds[mask] - test_ages[mask])
        max_error = errors.max()
        min_error = errors.min()
        mae = np.mean(errors)
        mse = np.mean(errors ** 2)

        ### MAE and bias per age range
        from sklearn.metrics import mean_absolute_error

        # true age
        y_true = test_ages

        # predicted age
        y_pred = preds

        # bins
        #bins = [18, 30, 40, 50, 60, 70, 90]
        bins = np.arange(
            15,
            100,
            5
        )

        test_df = pd.DataFrame(test_ages, columns=["TestAge"])
        # створення вікових груп
        test_df["AgeBin"] = pd.cut(y_true, bins=bins, include_lowest=True, right=False)

        # predictions
        test_df["PredAge"] = y_pred

        results = []

        for age_bin, group in test_df.groupby("AgeBin"):
            if len(group) > 0:
                mae = mean_absolute_error(
                    group["TestAge"],
                    group["PredAge"]
                )

                bias = np.mean(group["PredAge"]-group["TestAge"])

                center = (age_bin.left + age_bin.right) / 2
                results.append({
                    "AgeBin": age_bin,
                    "AgeBinCenter": center,
                    "MAE": mae,
                    "Bias": bias,
                    "N": len(group)

                })

        results_df = pd.DataFrame(results)

        print("Metrics by age bins!")
        print(results_df)


        self.plot_midle_age_of_bin_vs_MAE(results_df["AgeBinCenter"], results_df["MAE"], language=language)


        ### Residuals vs age_test ###################################################

        residuals = predictions - test_ages

        corr = np.corrcoef(
            test_ages,
            residuals
        )[0, 1]

        print("Correlation between age_test and residuals: " + str(corr))

        self.plot_age_vs_residuals(test_ages, residuals, language=language)

        ###############################################################################

        """
        import re
        numbers = re.split(',[]()', "[12, 14)")
        print(numbers)
        for index, row in results_df.iterrows():
            print(index, row['AgeBin'])
            ageBin = row["AgeBin"]
            numbers = re.split(',[]()', ageBin)
            print(numbers)
            left = numbers[0]
            right = numbers[1]
            print(left)
            print(right)
        """
        ##########################################################################


        distribution_normality_check = True
        """Checking distribution normality by Shapiro-Uilk test and Q-Q graphics"""


        if distribution_normality_check:
            print("\n\nEstimator distribution normality: \n")

            # For age column #################################################################
            stats.probplot(test_ages[mask], dist="norm", plot=plt)

            if language == "english":
                plt.title("Test ages")
                plt.ylabel(f"Test ages sample quantiles")
                plt.xlabel("Theoretical quantiles")
            elif language == "ukrainian":
                plt.title("Віки тестової вибірки")
                plt.ylabel(f"Квантилі віків тестової вибірки ")
                plt.xlabel("Теоретичні квантилі")

            plt.show()

            stat, p = shapiro(test_ages[mask])  # Shapiro-Uilk test
            is_normal_test = True if p > 0.05 else False
            print(f'Column test ages, P-value: {p:.5e}, is_normal: {is_normal_test}')

            # For age column #################################################################
            stats.probplot(preds[mask], dist="norm", plot=plt)
            if language == "english":
                plt.title("Predicted ages")
                plt.ylabel(f"Predicted ages sample quantiles")
                plt.xlabel("Theoretical quantiles")
            elif language == "ukrainian":
                plt.title("Вибірка передбачених віків")
                plt.ylabel(f"Квантилі вибірки передбачених віків")
                plt.xlabel("Теоретичні квантилі")

            plt.show()

            stat, p = shapiro(preds[mask])  # Shapiro-Uilk test
            is_normal_pred = True if p > 0.05 else False
            print(f'Column predicted ages, P-value: {p:.5e}, is_normal: {is_normal_pred}')



        # corr, _ = pearsonr(labels_np.flatten(), preds_np.flatten())  # Flatten для векторів
        if (not is_normal_test) or (not is_normal_pred):
            corr, _ = spearmanr(test_ages[mask], preds[mask])
        else:
            corr, _ = pearsonr(test_ages[mask], preds[mask])  # Flatten для векторів

        r2 = r2_score(test_ages[mask], preds[mask])

        print('Model folds:')
        print('R2:', r2)
        print("MAE: {0}; | MAX: {1}; | MIN: {2}".format(mae, max_error, min_error))
        print("MSE: {0}".format(mse))
        print("Correlation: {0}".format(corr))
        # print(f"Time: {execution_time}")
        column_width = 15

        print('|{:<{}}|{:<{}}|'.format('Real age', column_width, 'Predicted', column_width))
        print('|{:<{}}|{:<{}}|'.format('-' * column_width, column_width, '-' * column_width, column_width))

        for i in range(3):
            real_age = test_ages[mask][i]
            predicted_age = preds[mask][i]
            formatted_real_age = '{:.3f}'.format(real_age)
            formatted_predicted_age = '{:.3f}'.format(predicted_age)
            print('|{:<{}}|{:<{}}|'.format(formatted_real_age, column_width, formatted_predicted_age, column_width))

        self.plot_chronological_vs_predicted_age(test_ages[mask], preds[mask], corr, str(machine_learning_name), "Хронологічний вік",
                    "Прогнозований біологічний вік")



        """
        print(np.unique(preds[mask]))

        print("Var preds:", np.var(preds[mask]))
        print("Var ages:", np.var(test_ages[mask]))
        print("N:", len(test_ages[mask]))

        print("Preds stats:")
        print("min:", np.nanmin(preds))
        print("max:", np.nanmax(preds))
        print("unique:", len(np.unique(preds)))

        # Или подробнее:
        print("unique values:", np.unique(preds))"""
        if return_preds:
            return r2, mae, mse, corr, preds
        return r2, mae, mse, corr




    @abstractmethod
    def _train_model(self, train_data):
        pass













    @abstractmethod
    def clusters_number_input(self):
        pass




    # self.make_all_processes()

    def ages_distribution(self, rounded_intervals=True):

        if rounded_intervals:
            # Приклад даних
            data = self.data['age']
            data = pd.DataFrame(data)

            # Визначаємо інтервали та мітки
            bins = [20, 30, 40, 50, 60, 70, 80, 90]
            labels = ['20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90']

            # Створюємо нову колонку з інтервалами
            data['AgeBin'] = pd.cut(data['age'], bins=bins, labels=labels)

            # Побудова гістограми
            plt.hist(data['age'], bins=bins, edgecolor='black')
            plt.xlabel('Age Groups')
            plt.ylabel('Frequency')
            plt.title('Age Distribution in 10-Year Intervals')
            plt.grid(True, which='both', axis='x')
            plt.xticks(bins)  # Встановлюємо мітки на осі X для інтервалів
            plt.show()

            # Виводимо data для перевірки
            #print("Ages distribution data: " + data)

            # Обчислюємо частотність для кожної групи
            age_distribution = data['AgeBin'].value_counts().sort_index()

            # Вивід результату
            #print("Ages distribution: " + age_distribution)

        else:

            # Припустимо, що у нас є колонка 'Age' з віковими даними
            n, bins, patches = plt.hist(self.data['age'], bins=10)
            plt.title('Розподіл вікових груп')
            plt.xlabel('Вік')
            plt.ylabel('Кількість')
            # Додаємо сітку по границям бінів
            plt.grid(True, which='both', axis='x')

            plt.xticks(bins)  # Встановлюємо мітки по границям бінів
            # Створюємо гістограму та отримуємо дані про бінінг

            plt.show()

            # Можливо зробити, щоб виводилися дані про частотність у цьому випадку.


    #@abstractmethod
    #def train(self, C):
        #pass


    @abstractmethod
    def clusters_biological_age(self, ages_train_dataframe, indexes_of_persons_in_each_cluster):
        pass


    @abstractmethod
    def predict_age_for_sample(self, pacient, clusters_ages, centers):
        pass


    #@abstractmethod
    #def evaluate_on_test(self, test_X, test_ages, cluster_ages, centers, return_preds=False):
    #   pass

    @abstractmethod
    def _evaluate(self):
        pass

#################################################################################################
############################## K-means biological age detection #################################
#################################################################################################

class KMeansClusterBiologicalAgeEstimator(BaseClusterBiologicalAgeEstimator):
    def __init__(self, is_weighted = False):
        #super().__init__(folds=folds, validation=validation)
        super().__init__()
        self.is_weighted = is_weighted



    #def _train_clustering_model(self, C):
     #   self._train_kmeans(C)

    def input_interface (self):
        clustering_input = ci.ClusteringInterface()
        clusters_number = clustering_input.kmeans_clustering_input()
        return clusters_number

    def indexes_of_persons_of_each_cluster(self, labels):

        """ Find list of persons indexes for each cluster

            input:
                - labels - list with cluster labels, for each person as index
                            and element as cluster label
                    example: [ 1 0 2 0 1 0 2]

            output:

                - dictionary with indexes of persons (values) in each cluster (key) as in
                    example {0: [1, 3, 5], 1: [0, 4], 2: [2, 6]}
        """
        unique_clusters = np.unique(labels) # List of unique clusters, example [0, 1, 2]

        # Create a dictionary with an empty list for each unique class. It's correct variant
        indexes_of_persons_in_each_cluster = defaultdict(list)

        for index, cluster_number in enumerate(labels):
            indexes_of_persons_in_each_cluster[cluster_number].append(index)

        return indexes_of_persons_in_each_cluster


    def clusters_biological_age(self, ages_train_dataframe, labels):

        """ Mean ariphmetic biological age for each cluster

            input:
                ages_train_dataframe - dataframe only with ages from train set
                indexes_of_persons_in_each_cluster - dictionary with indexes of
                                                        persons in each claster

            output:
                dictionary with biological age of each cluster
                """


        if self.is_weighted:
            import pandas as pd
            # Наприклад age bins

            age_bins = pd.cut(ages_train_dataframe, bins=range(15, 100, 5), include_lowest=True, right=False)

            # Ваги: рідкісні вікові групи важливіші
            weights = compute_sample_weight(
                class_weight="balanced",
                y=age_bins
            )
        else:
            weights = np.ones(len(ages_train_dataframe))




        indexes_of_persons_in_each_cluster = self.indexes_of_persons_of_each_cluster(labels)

        dictionary_of_biological_age_for_each_cluster = {}

        for cluster_number in indexes_of_persons_in_each_cluster.keys():

            #summ = 0

            weighted_sum = 0
            weight_sum = 0

            persons_indexes_in_cluster = indexes_of_persons_in_each_cluster[cluster_number]

            for person_index in persons_indexes_in_cluster:

                #summ += ages_train_dataframe[person_index]
                #summ += ages_train_dataframe[person_index]*weights[person_index]
                age=ages_train_dataframe[person_index]
                w = weights[person_index]

                weighted_sum += w * age
                weight_sum += w

            #summ = summ / len(persons_indexes_in_cluster)
            #summ = summ / weights.sum()
            cluster_bio_age = weighted_sum / weight_sum
            dictionary_of_biological_age_for_each_cluster[cluster_number] = cluster_bio_age

            #dictionary_of_biological_age_for_each_cluster[cluster_number] = summ

        return dictionary_of_biological_age_for_each_cluster

    """Можна замість методів indexes_of_persons_of_each_cluster та clusters_biological_age
        def compute_cluster_ages(self, train_ages):
            self.cluster_ages = {}
            for c in range(self.n_clusters):
                idx = np.where(self.labels == c)[0]
                self.cluster_ages[c] = np.mean(train_ages[idx])
        """


    def fit(self, y, labels):
        """This method finds clusters biological age by ages dataframe and labels of persons membership
           in each cluster.
           input:
                Y - train ages
                labels - labels of persons membership in each cluster
                """

        # Biological age of clusters
        self.cluster_bio_age_ = self.clusters_biological_age(y, labels)
        return self



    def predict(self, labels):
        """Predict method. Predicts biological age by selected cluster
            input:
                labels - labels of cluster membership of test patients

            output:
                preds - predictions of biological age"""

        preds = []


        for cluster_number in labels:

            preds.append(
                self.cluster_bio_age_[cluster_number]
            )

        return np.array(preds)

    """
    Good for vector comparing!
        def biological_age (self, analysis):

            # Add normalisation for biomarkers !!!!!!!!!!!!!!!!!!!!!!
            min_dist = 100000000000
            min_index = 0
            for index, row in self.train_data_selected_features.iterrows():
                dist = np.linalg.norm(row-analysis)
                if dist < min_dist:
                    min_dist = dist
                    min_index = index

            print(self.train_ages.values[min_index])

    """

    """
    Good for handle predict for one patient!
    def cluster_by_center(self, pacient, centers):
        min_distance = 100000000
        min_index = 0
        for index, center in enumerate(centers):
            dist = distance.euclidean(center, pacient)
            if dist < min_distance:
                min_distance = dist
                min_index = index
        return min_index
    """

    """
    Good for handle predict for set of patients!
    def clusters_by_centers(self, X):
        cluster_numbers = []
        for x in X:
            cluster_number = self.cluster_by_center(x, self.centers_)

            cluster_numbers.append(cluster_number)
        return cluster_numbers
    """












##########################################################################################
############################## C-MEANS BIOLOGICAL AGE ESTIMATION #########################
##########################################################################################

class CMeansClusterBiologicalAgeEstimator(BaseClusterBiologicalAgeEstimator):
    #def __init__(self, folds, validation, m=2.0):
    def __init__(self, m=2.0):
        self.m = m
        super().__init__()
        #super().__init__(folds=folds, validation=validation)

        # self.n_clusters = n_clusters

    #def __init__(self, n_clusters, m=2.0):
    #    self.n_clusters = n_clusters
    #    self.m = m

    #def _train_clustering_model(self, C):

    #    self._train_cmeans(C, m=2)

    def clusters_number_input(self):
        self.clustering_interface = ci.ClusteringInterface()

        clusters_num = self.clustering_interface.cmeans_clustering_input()
        return clusters_num

    #######################################################################################
    #######################################################################################

    def clusters_biological_age_handmade(self, train_ages_dataframe, u):

        """Mean ariphmetic by each cluster bio age """

        clusters_bio_age = {}

        for cluster_number in range(len(u)):

            cluster_summ = 0

            for person_index, age in enumerate(train_ages_dataframe):
                # for person_index, age in enumerate(train_ages_dataframe['Age'].values):
                cluster_summ += age * u[cluster_number][person_index] # Сумуються віки пацієнтів, помножені на коефіцієнти
                                                                      # приналежності

            cluster_age = cluster_summ / np.sum(u[cluster_number])  ### !!!!!!!!!!!!!!! Ділиться на суму коефіцієнтів належності всіх пацієнтів кластера

            clusters_bio_age[cluster_number] = cluster_age

        return clusters_bio_age

    def clusters_biological_age(self, train_ages, u, m=2.0):   # Було m=1
        """Calculate biological age for each cluster.

            input:
                train_ages: array-like shape (N,) - віки навчальної вибірки
                u: array-like shape (C, N) - матриця належності (строка - кластер, стовпець - пацієнт)
                m: степень (fuzzifier). Якщо m != 1, використовуються ваги u**m
            output: numpy array shape (C,) - вік кожного кластеру каждого кластера
        """

        clusters_bio_age = {}   # Словник з номером кластера в якості ключа
                                # та біологічним віком в якості значення

        train_ages = np.asarray(train_ages).reshape(-1)  # (N,) Один стовпець
        u = np.asarray(u)  # (C, N)
        if u.shape[1] != train_ages.shape[0]:
            raise ValueError("u.shape[1] must equal len(train_ages)")

        #Параметр m в нечіткій кластеризації C-means
        if m == 1.0:
            weights = u
        else:
            weights = u ** m  # (C, N)

        # numerator: sum_i age_i * weight_{c,i}

        numer = weights.dot(train_ages)  # Розмір: (C,). Множення матриць.
        denom = weights.sum(axis=1)  # (C,) Сумує значення вздовж кожної строки

        # безопасное деление: если denom == 0 -> присвоим nan или 0 (здесь nan)
        with np.errstate(divide='ignore', invalid='ignore'):
            cluster_ages = np.divide(numer, denom)
        # если кто-то получился nan — можно заменить средним по train_ages или 0
        #nan_mask = np.isnan(cluster_ages)
        #if np.any(nan_mask):
        #    cluster_ages[nan_mask] = np.nanmean(train_ages)  # либо 0, либо другое значение

        for index, c_age in enumerate(cluster_ages):
            clusters_bio_age[index] = c_age

        return clusters_bio_age  # (C,)


    #########################################################################################
    #########################################################################################

    def membership_from_distances(self, x, centers, m=2.0, eps=5e-3): #m=2 eps=1e-12
        """
        Вычислить степени принадлежности нового образца x к кластерам по центрам.
        x: array-like shape (F,) за кількістю ознак
        m: fuzzifier (обычно 2.0)
        Возвращает: memberships array shape (C,)
        Формула:
            u_c = 1 / sum_k ( (d_c / d_k)^{2/(m-1)} )
        Особые случаи:
            если d_c == 0 (точно на центре) => u_c = 1, остальные 0
        """
        C = centers.shape[0]

        x_reshaped = np.asarray(x).reshape(-1) # Column array
        # расстояния Евклида (L2)
        dists = np.linalg.norm(centers - x_reshaped, axis=1)  # (C,) Евклидово расстояние между двумя векторами

        # если какой-то d == 0 -> принадлежность 1 к этому кластеру
        zero_idx = np.where(dists <= eps)[0] # np.where(dists <= eps) возвращает индексы, где расстояние ≤ eps.

                                                #Формат: (array([...]),)

                                                #[0] берёт первый элемент кортежа → получаем сам массив индексов.все индексы центров, которые почти совпадают с точкой x
        if zero_idx.size > 0:
            u = np.zeros(C, dtype=float) # Create a 1D array of C float zeros
            # если попал точно на несколько центров (маловероятно) — распределим равномерно между ними
            u[zero_idx] = 1.0 / zero_idx.size
            return u

        if m <= 1.0:
            # при m=1 формула сводится к обратным расстояниям (но это нестандартно)
            # реализуем общую формулу с экспонентом p = 2/(m-1) -> при m->1 p->inf, поэтому избегаем
            p = 2.0  # fallback
        else:
            p = 2.0 / (m - 1.0)

        # вычисляем u_c
        # u_c = 1 / sum_k ( (d_c / d_k) ** p )
        # численно стабильнее: ratios = (dists[:, None] / dists[None, :]) ** p
        """dists[:, None] — превращает в колонку (C,1)

            Например, [d1,d2,d3] → [[d1],[d2],[d3]]

            dists[None, :] — превращает в строку (1,C)

            Например, [d1,d2,d3] → [[d1,d2,d3]]"""
        ratios = (dists[:, None] / dists[None, :]) ** p  # (C, C)
        denom = ratios.sum(axis=1)  # (C,)
        u = 1.0 / denom
        # нормировка (должно быть уже нормировано)
        u = u / u.sum()
        return u







    """Old version. For removing!
    def evaluate_on_test(self, test_X, test_ages, cluster_ages, centers, m=3.0, return_preds=False):
    """
    #Посчитать MAE на тестовой выборке.
    #test_X: array-like shape (N_test, F)
    #test_ages: array-like shape (N_test,)
    #   cluster_ages: array-like shape (C,)
    #    Возвращает: MAE (и опционально список предсказаний)
    """
        test_X = np.asarray(test_X)
        test_ages = np.asarray(test_ages).reshape(-1)
        if test_X.shape[0] != test_ages.shape[0]:
            raise ValueError("test_X and test_ages must have same first dimension")

        preds = []
        for x in test_X:
            preds.append(self.predict_age_for_sample(x, cluster_ages, centers, m=m))
        preds = np.array(preds, dtype=float)
        # можно игнорировать nan или выбрасывать
        mask = ~np.isnan(preds)
        if not np.any(mask):
            raise ValueError("All predictions are NaN")

        errors = np.abs(preds[mask] - test_ages[mask])
        max_error = errors.max()
        min_error = errors.min()
        mae = np.mean(errors)
        mse = np.mean(errors ** 2)

        # corr, _ = pearsonr(labels_np.flatten(), preds_np.flatten())  # Flatten для векторів
        corr, _ = pearsonr(test_ages[mask], preds[mask])  # Flatten для векторів
        r2 = r2_score(test_ages[mask], preds[mask])

        print('Model folds:')
        print('R2:', r2)
        print("MAE: {0}; | MAX: {1}; | MIN: {2}".format(mae, max_error, min_error))
        print("MSE: {0}".format(mse))
        print("Correlation: {0}".format(corr))

        #mae = np.mean(np.abs(preds[mask] - test_ages[mask])) Було так
        if return_preds:
            return r2, mae, mse, corr, preds
        return r2, mae, mse, corr
    """

    def _evaluate(self, test_data_scaled, test_ages, clusters_bio_age, centers):
        # self.test_ages = self.test_ages.reset_index(drop=True)

        r2, mae, mse, corr, preds = self.evaluate_on_test(
            test_data_scaled,
            test_ages,
            clusters_bio_age,
            centers,
            m=2,
            return_preds=True
        )

        return r2, mae, mse, corr, preds

    def fit(self, train_ages, u):
        """This method finds clusters biological age by ages dataframe and labels of persons membership
                   in each cluster.
                   input:
                        #X - train data imputed, preprocessed and scaled
                        Y - train ages"""
            #centers, u = \
            #    self.ClAnalysis.cmeans_clustering(train_data_scaled, clusters_num, self.m)

            # pca = pca_complex.plot_pca(train_data_scaled, u, centers, False, None, False)

        """centers: numpy array shape (C, n_features) - центры кластеров в признаковом пространстве"""
        clusters_bio_age_dict_AI = self.clusters_biological_age(train_ages, u, self.m)

        clusters_bio_age = [clusters_bio_age_dict_AI[k] for k in sorted(clusters_bio_age_dict_AI)]

        self.cluster_bio_age_ = clusters_bio_age

        return self
        #return centers, u, clusters_bio_age

        #self.centers, self.u = fuzzy_c_means_fit(X, C=self.n_clusters, m=self.m)
        #self.compute_cluster_ages(y)



    """
    def predict_age_for_sample(self, x, cluster_ages, centers, m=2.0):
    """
    #Для одного примера x: вычислить принадлежности по центрам и вернуть предсказанный возраст.
    #cluster_ages: array (C,) - возраст каждого кластера
    """
        u_x = self.membership_from_distances(x, centers, m=m)
        # предсказание — взвешенное среднее cluster_ages по весам u_x
        # сумма u_x = 1, но на всякий случай:
        denom = u_x.sum()
        if denom == 0:
            # защитное поведение
            return np.nan
        return float(np.dot(u_x, cluster_ages) / denom)
    """


    def predict(self, u_x):
        """Розрахувати та повернути передбачений біологічний вік за матрицею належності u. Для
        пацієнтів кількості N оцінюється біологічний вік. Якщо u_x розміру (C, 1), розраховується
        біологічний вік для одного пацієнта. Передбачення - зважене середнє cluster_ages по
        вагам u_x. Сума u_x = 1, але про всяк випадок ділиться на суму в матриці належності для
        заданого пацієнта.

        u_x може розраховуватися як

        u_x = self.membership_from_distances(x, centers, m=m)

        або з cmeans.predict()

        input:
            u_x: матриця належності розміру (C, N).
        output:
            bio_age: вектор стовпець оцінених біологічних віків для пацієнтів

        """


        clusters_ages = np.transpose(np.array(self.cluster_bio_age_)) # cluster_ages: array (C,) - возраст каждого кластера
        u_x = np.transpose(u_x)

        #Check for u_x.ndim == 1 !!!! Вроде бы нормально, делиться на единицу
        if u_x.ndim == 1:
            denom = u_x.sum()
            return np.nan if denom == 0 else float(u_x @ clusters_ages / denom)

        numer = u_x @ clusters_ages
        denom = u_x.sum(axis=1)

        predicted_bio_age = np.divide(
            numer,
            denom,
            out=np.full_like(numer, np.nan),
            where=denom != 0
        )

        return predicted_bio_age



class MSTClusterBiologicalAgeEstimator(BaseClusterBiologicalAgeEstimator):
    def __init__(self):
        """
        k_edges:
            1  — проекция на ближайшее ребро
            >1 — гибрид (медиана)
        """




    def build_mst(X):
        dist = squareform(pdist(X))
        G = nx.Graph()

        for i in range(len(X)):
            for j in range(i + 1, len(X)):
                G.add_edge(i, j, weight=dist[i, j])

        mst = nx.minimum_spanning_tree(G)
        return mst


    # -----------------------------
    # FIT
    # -----------------------------
    def fit(self, subgraphs, labels, X, ages):


        self.subgraphs = subgraphs
        #comp = labels == labels[patient_idx]
        self.X = np.asarray(X)
        #self.ages = np.asarray(ages)
        self.ages = ages
        # 1 MST
        """
        #dist_matrix = cdist(self.X, self.X)
        #mst_sparse = minimum_spanning_tree(dist_matrix)

        #!!!self.mst_graph = nx.from_scipy_sparse_array(tree)
        #!!!self.cluster_graph = nx.from_scipy_sparse_array(cluster_graph)

        #print(self.mst_graph)
        #print(self.cluster_graph)"""
        # 2 якорь (минимальный возраст)
        self.labels = labels

        self.roots = {}

        """!!!
        self.subgraphs = defaultdict(nx.Graph)
        coo = cluster_graph.tocoo()
        edges = list(zip(coo.row, coo.col))
        for edge in edges:
            v1 = edge[0]
            v2 = edge[1]
            edge_cluster = labels[v1]
            self.subgraphs[edge_cluster].add_edge(v1, v2, weight=np.linalg.norm(self.X[v1] - self.X[v2])) #Зробити weight більш універсальним
        """


        # For every cluster find root with minimum age
        for label in set(labels):
            indexes_of_label_in_labels = np.where(labels == label)[0]
            label_cluster_ages = self.ages[indexes_of_label_in_labels]
            relative_index = np.argmin(label_cluster_ages)
            self.roots[label] = indexes_of_label_in_labels[relative_index] # Global index

        pass
        pass
        # Тут продовжити.
        self.geodesic_clusters = {}

        g_vals = {}
        a_vals = {}

        self.geo_min_clusters = {}
        self.geo_max_clusters = {}
        self.age_min_clusters = {}
        self.age_max_clusters = {}

        for cluster in self.subgraphs.keys():

            # 3 геодезические расстояния
            self.geodesic_clusters[cluster] = nx.single_source_dijkstra_path_length(
                self.subgraphs[cluster], self.roots[cluster], weight="weight"
            )

            # 4 нормализация геодезики → возраст
            g_vals[cluster] = np.array(list(self.geodesic_clusters[cluster].values()))
            a_vals[cluster] = self.ages[list(self.geodesic_clusters[cluster].keys())]

            self.geo_min_clusters[cluster] = g_vals[cluster].min()
            self.geo_max_clusters[cluster] = g_vals[cluster].max()
            self.age_min_clusters[cluster] = a_vals[cluster].min()
            self.age_max_clusters[cluster] = a_vals[cluster].max()

            #self.geo_min, self.geo_max = g_vals.min(), g_vals.max()
            #self.age_min, self.age_max = a_vals.min(), a_vals.max()


        pass
        pass
        return self

    def _geo_to_age(self, g, cluster):
        """Интерполяция возраста"""
        if self.geo_max_clusters[cluster] == self.geo_min_clusters[cluster]:
            return float(self.age_min_clusters[cluster])
        return self.age_min_clusters[cluster] + (g - self.geo_min_clusters[cluster]) * (
                (self.age_max_clusters[cluster] - self.age_min_clusters[cluster]) / (self.geo_max_clusters[cluster] - self.geo_min_clusters[cluster])
        )





    def predict(self, edges):

        preds = []

        for patient_index in edges.keys():
            #geo_candidates = []
            # Тут geo_candidates для одного ребра
            geo_candidates = {}
            for _, i, j, t, label in edges[patient_index]:
                g_i = self.geodesic_clusters[label][i]
                edge_len = np.linalg.norm(self.X[j] - self.X[i])
                g_x = g_i + t * edge_len
                geo_candidates[label] = g_x



            # values и keys отдельно
            labels = np.array(list(geo_candidates.keys()))
            values = np.array(list(geo_candidates.values()))

            # 1 медиана по значениям
            g_final = np.median(values)

            # 2 индекс значения, ближайшего к медиане
            idx = np.argmin(np.abs(values - g_final))

            # 3 соответствующий ключ
            label_median = labels[idx]

            preds.append(self._geo_to_age(g_final, label_median))

        return np.array(preds)


class NearestVectorBiologicalAgeEstimator(BaseClusterBiologicalAgeEstimator):
    def __init__(self, smoothy=False):
        """
        k_edges:
            1  — проекция на ближайшее ребро
            >1 — гибрид (медиана)
        """
        self.smoothy = smoothy




    # -----------------------------
    # FIT
    # -----------------------------
    def fit(self, x_train, ages_train):
        self.x_train = x_train
        self.ages_train = ages_train





    def predict(self, X_test):
        X_test = np.asarray(X_test)
        preds = []

        if self.smoothy:
            for x_test in X_test:
                dists = []
                alphas = []
                for i, x_train in enumerate(self.x_train):
                    dist = np.linalg.norm(x_train - x_test)
                    dists.append(dist)
                    alpha = 1 / dist
                    alphas.append(alpha)



                summ_alphas = np.array(alphas).sum()

                age_summ = 0
                for i in range(len(self.ages_train)):
                    age_summ += alphas[i] * self.ages_train[i]

                age_summ = age_summ / summ_alphas

                preds.append(age_summ)
        else:
            for x_test in X_test:
                dists = []

                for i, x_train in enumerate(self.x_train):
                    dist = np.linalg.norm(x_train - x_test)
                    dists.append(dist)


                min_dist_index = argmin(dists)
                predicted_age = self.ages_train[min_dist_index]




                preds.append(predicted_age)


        return np.array(preds)



class MeanByAgeGroupsBottleneckEstimator(BaseClusterBiologicalAgeEstimator):
    def __init__(self):
        """
        k_edges:
            1  — проекция на ближайшее ребро
            >1 — гибрид (медиана)
        """





    # -----------------------------
    # FIT
    # -----------------------------
    def fit(self, x_train, ages_train):

        # Only features without age
        #features = df.columns.drop(self.age_col)
        #self.features_ = list(features)

        age_min = int(ages_train.min())
        age_max = int(ages_train.max())

        self.bin_width = 5
        # Age bins
        self.bins_ = np.arange(
            age_min,
            age_max + self.bin_width,
            self.bin_width
        )
        x_train = pd.DataFrame(x_train)
        x_train["age_bin"] = pd.cut(
            ages_train,
            bins=self.bins_,
            include_lowest=True
        )

        # mean по бінах
        self.bin_means_ = (
            x_train
            .groupby("age_bin", observed=True).mean()
        )

        pass
        pass
        pass







    def predict(self, X_test):
        X_test = np.asarray(X_test)
        preds = []

        for row in X_test:
            list_of_age_groups = []
            for i, test_col_value in enumerate(row):
                # Find the index of the row with the value closest to the
                column = self.bin_means_.iloc[:,i]
                closest_idx = (column - test_col_value).abs().idxmin()
                #closest_row = self.bin_means_.loc[closest_idx]
                list_of_age_groups.append(closest_idx)

            max_age_group = max(list_of_age_groups)
            preds.append(max_age_group.mid)




        return np.array(preds)

def load_dataset_with_biomarkers(provider, version, datasettype, sex, is_hight_correlated_features):
    """Function for loading dataframe

           :param path: path to file with database
           :param sex:  sex of persons in database
           :param is_hight_correlated_features:
           :param datasettype: type of dataset
           """

    path_to_dataset = fr'../datasets/{provider.name}/{version.name}/Excel/Filled empty/{datasettype.name.lower()}_filled_empty_by_'


    # First attribute - age
    dataset_attributes = ['age']

    features, method = fd.determine_features_and_method(version, datasettype, False)

    dataset_attributes += features

    data = None

    path = path_to_dataset+method+"_method.xlsx"

    try:
        data = pd.read_excel(path,
                                  sheet_name=sex.name,
                                  usecols=dataset_attributes)

        print('Data was imported!')

    except FileNotFoundError:
        print('File was not found!')
        sys.exit(1)


    return data




def bio_age_estimating(provider, version, type, sex, hcf):

    dataframe = load_dataset_with_biomarkers(provider, version, type, sex, hcf)

    cbae = ClusterBiologicalAgeEstimator(dataframe)

def get_correlations_info(high_correlation_features, train_X_Y, test_X_Y, fold, language, calculate_shap=False):
    selector = cors.CorrelationSelector(high_correlation_features=high_correlation_features, distribution_normality_check=False, fold=fold, print_correlations=True, is_remove_multicolinearity=True, language=language, is_shap=calculate_shap)
    selector.fit(train_X_Y)
    train_X_Y = selector.transform(train_X_Y)
    test_X_Y = selector.transform(test_X_Y)
    result = selector.get_correlation_dictionary()
    features = selector.get_correlations()
    return result, features, train_X_Y, test_X_Y


def find_num_of_clusters_by_best_silhouette_kmeans(high_correlation_features, X_train_with_ages, min_num_of_clusters, max_num_of_clusters, language, is_complete_case=False, fold="Simple", is_shap=False):
    """Function for finding number of clusters by the best silhouette score"""


    # Example for finding optimal k
    silhouette_scores = []

    for num_clusters in range(min_num_of_clusters, max_num_of_clusters):
        pipeline = Pipeline(steps=[
            ("corr_select", cors.CorrelationSelector(high_correlation_features=high_correlation_features, method="spearman", is_complete_case=is_complete_case, fold=fold, print_correlations=False, is_shap=is_shap)),

            ("age_imputer", abi.AgeBinImputer(
                age_col="age",
                bin_width=5
            )),
            #("iqr", op.IQRClipper(factor=1.5)),
            ("age_keeper", ak.AgeKeeper(age_col="age")),
            ("scaler", StandardScaler()),
            ("cluster", ca.KMeansClusterer(n_clusters=num_clusters, is_weighted=False, random_state=42))
        ])

        # 1 обучаем pipeline
        # 1 обучаем pipeline
        age = X_train_with_ages["age"]
        pipeline.fit(X_train_with_ages, age)

        # 2 transform train (без cluster)
        X_train_transformed = pipeline[:-1].transform(X_train_with_ages)

        clusterer = pipeline.named_steps["cluster"]

        # 3 labels train
        centers = clusterer.cluster_centers_
        labels = clusterer.labels_

        silhouette_avg = silhouette_score(X_train_transformed, labels)
        silhouette_scores.append(silhouette_avg)

    plt.plot(range(min_num_of_clusters, max_num_of_clusters), silhouette_scores, marker='o')
    if language=="english":
        plt.title('Silhouette Score vs. Number of Clusters')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Silhouette Score')
    if language=="ukrainian":
        plt.title('Силуетний коефіцієнт  vs. Кількість кластерів')
        plt.xlabel('Кількість кластерів (k)')
        plt.ylabel('Силуетний коефіцієнт')
    plt.grid(axis='x')
    plt.show()

    arg_max_silhouette_socre = np.argmax(silhouette_scores)

    clusters_number = arg_max_silhouette_socre + min_num_of_clusters



    return clusters_number, silhouette_scores[arg_max_silhouette_socre]



def one_of_weighted_kmeans(high_correlation_features, X_train_with_ages, X_test_with_ages, is_complete_case_correlation, fold, num_of_clusters, is_cluster_weighted, is_estimator_weighted, language, is_shap):
    age = X_train_with_ages["age"]

    pipeline = Pipeline(steps=[
            ("corr_select", cors.CorrelationSelector(high_correlation_features=high_correlation_features, method="spearman",
                                                     is_complete_case=is_complete_case_correlation, fold=fold, language=language, is_shap=is_shap)),

            ("age_imputer", abi.AgeBinImputer(
                age_col="age",
                bin_width=5
            )),
            #("iqr", op.IQRClipper(factor=1.5)),
            ("age_keeper", ak.AgeKeeper(age_col="age")),
            ("scaler", StandardScaler()),
            ("cluster", ca.KMeansClusterer(n_clusters=num_of_clusters, is_weighted=is_cluster_weighted, random_state=42))
        ])

    pipeline.fit(X_train_with_ages, age)    #Fit calls transform

    # 2 transform train (без cluster)
    print("Hello!")
    X_train_transformed = pipeline[:-1].transform(X_train_with_ages)

    clusterer = pipeline.named_steps["cluster"]

    # ️3 labels train
    centers = clusterer.cluster_centers_
    labels = clusterer.labels_

    print("TRAIN ROWS: {0}".format(X_train_transformed.shape[0]))
    """
        if validation == ds.Validation.simple:
            clusters_number = KMeansCBAEstimator.input_interface()
            KMeansCBAEstimator.n_clusters = clusters_number
        else:
            pass
    """
    """
                self.clustering_interface = ci.ClusteringInterface()

                self.ClAnalysis.elbow(train_data_scaled, range(1, 11))

            """

    ##########################################################################################
    # 5
    age_train = pipeline.named_steps["age_keeper"].get_age()

    X_test_transformed = pipeline[:-1].transform(X_test_with_ages)
    print("World!")
    test_labels = clusterer.predict(X_test_transformed)

    # 6 silhouette на test
    # test_silhouette_score = silhouette_score(X_test_transformed, test_labels)

    # print("SILHOUETTE SCORES:")
    # print("Sihouette score for train dataset: {0}".format(best_silhouette))
    # print("Sihouette score for test dataset: {0}".format(test_silhouette_score))
    """

           print(f"Fold {fold_idx + 1}: silhouette = {score:.4f}")

           """

    # Only after transform X_test_with_ages
    age_test = pipeline.named_steps["age_keeper"].get_age()

    KMeansCBAEstimator = KMeansClusterBiologicalAgeEstimator(is_weighted=is_estimator_weighted)

    KMeansCBAEstimator.fit(age_train, labels)
    predictions = KMeansCBAEstimator.predict(test_labels)

    # 6 silhouette на test
    test_silhouette_score = silhouette_score(X_test_transformed, test_labels)




    r2, mae, mse, corr = KMeansCBAEstimator.evaluate_on_test(predictions, age_test, language, "K-means")

    return test_silhouette_score, r2, mae, mse, corr, predictions, age_test, pipeline, clusterer, KMeansCBAEstimator, X_train_transformed, labels 

def pipeline_cycle_kmeans(high_correlation_features, X_train_with_ages, X_test_with_ages, is_complete_case_correlation, fold_plot, fold="Simple", language="english", calculate_shap=False):
    clusters_number, best_silhouette = find_num_of_clusters_by_best_silhouette_kmeans(high_correlation_features=high_correlation_features, X_train_with_ages=X_train_with_ages,
        min_num_of_clusters = 2, max_num_of_clusters = 30,language=language, is_complete_case=is_complete_case_correlation, fold=fold, is_shap=calculate_shap)

    is_clusterer_weighted = False
    is_estimator_weighted = False

    test_silhouette_score, r2, mae, mse, corr, predictions, age_test, pipeline, clusterer, KMeansCBAEstimator, X_train_transformed, labels = one_of_weighted_kmeans(high_correlation_features, X_train_with_ages, X_test_with_ages, is_complete_case_correlation, fold, clusters_number, is_clusterer_weighted, is_estimator_weighted, language, is_shap=calculate_shap)

    print("SILHOUETTE SCORES:")
    print("Sihouette score for train dataset: {0}".format(best_silhouette))
    print("Sihouette score for test dataset: {0}".format(test_silhouette_score))
    
    data = {'cluster weighted: {0}'.format(is_clusterer_weighted): predictions, "estimator weighted: {0}".format(is_estimator_weighted): predictions, "age_test": age_test}

    df = pd.DataFrame(data)
    print(df)





    biomarker_columns = X_train_with_ages.drop(columns=["age"]).columns
    if fold_plot == fold or fold_plot == "All":  # 3
        plot_pca_and_tsne(X_train_transformed, labels, biomarker_columns, language)

    if calculate_shap:
        def full_predict(X_raw):
            """
            X_raw: numpy array или DataFrame исходных признаков (БЕЗ возраста)
            return: biological age predictions
            """

            # 2️⃣ transform train (без cluster)
            X_transformed = (pipeline[:-1].
                             transform(X_raw))

            # clusterer = pipeline.named_steps["cluster"]

            # 3️⃣ labels train
            # centers = clusterer.cluster_centers_
            # labels = clusterer.labels_

            # X_test_transformed = pipeline[:-1].transform(X_test_with_ages)

            labels = clusterer.predict(X_transformed)

            # 6️⃣ silhouette на test
            # test_silhouette_score = silhouette_score(X_test_transformed, test_labels)

            predictions = KMeansCBAEstimator.predict(labels)

            return predictions


        import shap

        #explainer = shap.KernelExplainer(
        #    full_predict,
        #    X_train_with_ages
        #)
        masker = shap.maskers.Independent(X_train_with_ages)

        explainer = shap.Explainer(
            full_predict,
            masker,
            #feature_names=X_train_with_ages.columns
            feature_names=pipeline.named_steps["corr_select"].get_correlations()
        )

        shap_values = explainer(X_test_with_ages)
        #shap.plots.waterfall(shap_values[0])

        correlations = pipeline.named_steps["corr_select"].get_correlations()
        cols = [c for c in shap_values.feature_names if c in correlations]

        plot_shap(shap_values, cols)




    #test_labels_handle = KMeansCBAEstimator.clusters_by_centers(X_test_transformed)

    """
    if len(test_labels) == len(test_labels_handle):
        print("Equals!")
        for i in range(0, len(test_labels), 1):
            if test_labels[i] != test_labels_handle[i]:
                print("Not equals")
                break
    """

    result = (r2, mae, mse, corr, predictions)
    return result

def plot_pca_and_tsne(X_train_transformed, membership_matrix, biomarker_columns, language):

    with_reduction = False
    if X_train_transformed.shape[1] == 3:
        n_components = 3
        with_reduction = False
    elif X_train_transformed.shape[1] == 2:
        n_components = 2
        with_reduction = False
    elif X_train_transformed.shape[1] >= 4:
        n_components = 3
        with_reduction = True

    # 4️⃣ PCA (ТОЛЬКО для визуализации) #######################################################
    title = f"Train data (PCA, 3D)"
    pca_visualizer = pc.Visualizer(n_components=n_components, with_reduction=with_reduction, columns=biomarker_columns, language=language, plot_every_n_folds=1, visualizer_type=VisualizerType.PCA)
    pca_visualizer.fit(X_train_transformed)
    pca_visualizer.plot_reduction(X_train_transformed, y=None, title=title, gradient=False)
    #pca = pca_complex.plot_pca(X_train_transformed, labels, centers, False, None, False)

    #  t-SNE (ТОЛЬКО для визуализации) #######################################################
    title = f"Train data (t-SNE, 3D)"
    tsne_visualizer = pc.Visualizer(n_components=n_components, with_reduction=with_reduction, columns=biomarker_columns, language=language,  plot_every_n_folds=1, visualizer_type=VisualizerType.TSNE)
    tsne_visualizer.fit(X_train_transformed)
    tsne_visualizer.plot_reduction(X_train_transformed, y=None, title=title, gradient=False)

    # 4️⃣ PCA (ТОЛЬКО для визуализации кластеров) #######################################################
    title = f"Train data (PCA, 3D)"
    pca_visualizer_clusters = pc.Visualizer(n_components=n_components, with_reduction=with_reduction, columns=biomarker_columns, language=language, plot_every_n_folds=1, visualizer_type=VisualizerType.PCA)
    pca_visualizer_clusters.fit(X_train_transformed)
    pca_visualizer_clusters.plot_reduction(X_train_transformed, y=None, title=title, membership_matrix=membership_matrix, gradient=False)

    #  t-SNE (ТОЛЬКО для визуализации кластеров) #######################################################
    title = f"Train data (t-SNE, 3D)"
    tsne_visualizer_clusters = pc.Visualizer(n_components=n_components, with_reduction=with_reduction, columns=biomarker_columns, language=language, plot_every_n_folds=1, visualizer_type=VisualizerType.TSNE)
    tsne_visualizer_clusters.fit(X_train_transformed)
    tsne_visualizer_clusters.plot_reduction(X_train_transformed, y=None, title=title, membership_matrix=membership_matrix, gradient=False)

def find_num_of_clusters_by_best_silhouette_сmeans(high_correlation_features, X_train_with_ages, min_num_of_clusters, max_num_of_clusters, c_means_m, is_complete_case=False, fold="Simple", calculate_shap=False):
    """Function for finding number of clusters by the best silhouette score"""

    fclust = importr('fclust')

    # Example for finding optimal k
    silhouette_scores = []

    for num_clusters in range(min_num_of_clusters, max_num_of_clusters):


        pipeline = Pipeline(steps=[
            ("corr_select", cors.CorrelationSelector(high_correlation_features=high_correlation_features, method="spearman", is_complete_case=is_complete_case,fold=fold, print_correlations=False, is_shap=calculate_shap)),


            ("age_imputer", abi.AgeBinImputer(
                age_col="age",
                bin_width=5
            )),
            #("iqr", op.IQRClipper(factor=1.5)),
            ("age_keeper", ak.AgeKeeper(age_col="age")),
            ("scaler", StandardScaler()),
            ("cluster", ca.CMeansClusterer(n_clusters=num_clusters, m=c_means_m, error=0.005, maxiter=1000, random_state=42))

        ])

        # 1️⃣ обучаем pipeline
        pipeline.fit(X_train_with_ages)

        # 2️⃣ transform train (без cluster)
        X_train_transformed = pipeline[:-1].transform(X_train_with_ages)

        clusterer = pipeline.named_steps["cluster"]

        # 3️⃣ labels train
        labels = clusterer.labels_
        centers = clusterer.cluster_centers_
        u = clusterer.membership_matrix_

        u_transposed = u.T
        # Activate automatic conversion for Pandas DataFrames
        # robjects.conversion.Converter.context = robjects.conversion.pandas_converter

        df_X_train_transformed = pd.DataFrame(X_train_transformed)
        df_u_transposed = pd.DataFrame(u_transposed)


        with localconverter(default_converter + pandas2ri.converter):
            X = conversion.py2rpy(df_X_train_transformed)
            u = conversion.py2rpy(df_u_transposed)

            silhuette_fuzzy = fclust.SIL(X, u)

            # извлекаем средний fuzzy silhouette
            # fuzzy_sil = silhuette_fuzzy.rx2("FS")[0]
            fuzzy_silhouette_avg = silhuette_fuzzy[1][0]
            #print("Fuzzy silhouette:", fuzzy_sil)
            silhouette_scores.append(fuzzy_silhouette_avg)


    plt.plot(range(min_num_of_clusters, max_num_of_clusters), silhouette_scores, marker='o')
    if language=="english":
        plt.title('Fuzzy Silhouette Score vs. Number of Clusters')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Silhouette Score')
    if language=="ukrainian":
        plt.title('Нечіткий силуетний коефіцієнт  vs. Кількість кластерів')
        plt.xlabel('Кількість кластерів (k)')
        plt.ylabel('Силуетний коефіцієнт')


    plt.grid(axis='x')
    plt.show()

    arg_max_silhouette_socre = np.argmax(silhouette_scores)

    clusters_number = arg_max_silhouette_socre + min_num_of_clusters

    return clusters_number, silhouette_scores[arg_max_silhouette_socre]



def pipeline_cycle_cmeans(high_correlation_features, X_train_with_ages, X_test_with_ages, is_complete_case_correlation, fold_plot, fold, language, calculate_shap, c_means_m):
    clusters_number, best_silhouette = find_num_of_clusters_by_best_silhouette_сmeans(high_correlation_features=high_correlation_features, X_train_with_ages=X_train_with_ages,
        min_num_of_clusters=2, max_num_of_clusters=30, c_means_m=c_means_m, is_complete_case=is_complete_case_correlation, fold=fold, calculate_shap=calculate_shap)

    pipeline = Pipeline(steps=[
        ("corr_select", cors.CorrelationSelector(high_correlation_features=high_correlation_features, method="spearman",is_complete_case=is_complete_case_correlation, fold=fold, is_shap=calculate_shap)),

        ("age_imputer", abi.AgeBinImputer(
            age_col="age",
            bin_width=5
        )),
        #("iqr", op.IQRClipper(factor=1.5)),
        ("age_keeper", ak.AgeKeeper(age_col="age")),
        ("scaler", StandardScaler()),
        (
        "cluster", ca.CMeansClusterer(n_clusters=clusters_number, m=c_means_m, error=0.005, maxiter=1000, random_state=42))

    ])





    # 1️⃣ обучаем pipeline
    pipeline.fit(X_train_with_ages)

    # 2️⃣ transform train (без cluster)
    X_train_transformed = pipeline[:-1].transform(X_train_with_ages)


    clusterer = pipeline.named_steps["cluster"]

    # 3️⃣ labels train
    labels = clusterer.labels_
    centers = clusterer.cluster_centers_
    u = clusterer.membership_matrix_

    """
    if validation == ds.Validation.simple:
        clusters_number = KMeansCBAEstimator.input_interface()
        KMeansCBAEstimator.n_clusters = clusters_number
    else:
        pass
    """


    # pca = pca_complex.plot_pca(train_data_scaled, u, centers, False, None, False)

    ##########################################################################################



    """

           print(f"Fold {fold_idx + 1}: silhouette = {score:.4f}")

           """


    """
    if len(test_labels) == len(test_labels_handle):
        print("Equals!")
        for i in range(0, len(test_labels), 1):
            if test_labels[i] != test_labels_handle[i]:
                print("Not equals")
                break
    """











    # train_age
    age_train = pipeline.named_steps["age_keeper"].get_age()

    X_test_transformed = pipeline[:-1].transform(X_test_with_ages)

    # Only after transform X_test_with_ages
    age_test = pipeline.named_steps["age_keeper"].get_age()

    CMeansCBAEstimator = CMeansClusterBiologicalAgeEstimator(m=c_means_m)

    CMeansCBAEstimator.fit(age_train, u=u)
    #u_handle = CMeansCBAEstimator.membership_from_distances(X_test_transformed, centers=centers)
    clusterer.predict(X_test_transformed)


    test_membership = clusterer.membership_matrix_
    predictions = CMeansCBAEstimator.predict(test_membership)


    r2, mae, mse, corr = CMeansCBAEstimator.evaluate_on_test(predictions, age_test,language, "C-means")

    fclust = importr('fclust')

    u_transposed = test_membership.T
    # Activate automatic conversion for Pandas DataFrames
    # robjects.conversion.Converter.context = robjects.conversion.pandas_converter

    df_X_test_transformed = pd.DataFrame(X_test_transformed)
    df_u_transposed = pd.DataFrame(u_transposed)
    fclust = importr('fclust')

    with localconverter(default_converter + pandas2ri.converter):
        X = conversion.py2rpy(df_X_test_transformed)
        u_rpy = conversion.py2rpy(df_u_transposed)

        silhuette_fuzzy = fclust.SIL(X, u_rpy)

        # извлекаем средний fuzzy silhouette
        # fuzzy_sil = silhuette_fuzzy.rx2("FS")[0]
        test_silhouette_score = silhuette_fuzzy[1][0]

    # 6️⃣ silhouette на test
    print("SILHOUETTE SCORES:")
    print("Fuzzy Sihouette score for train dataset: {0}".format(best_silhouette))
    print("Fuzzy Sihouette score for test dataset: {0}".format(test_silhouette_score))

    """
    if len(test_labels) == len(test_labels_handle):
        print("Equals!")
        for i in range(0, len(test_labels), 1):
            if test_labels[i] != test_labels_handle[i]:
                print("Not equals")
                break
    """






    #explainer = shap.KernelExplainer(
    #    full_predict,
    #    X_train_with_ages
    #)

    # 4️⃣ PCA (ТОЛЬКО для визуализации) ######################################################

    biomarker_columns = X_test_with_ages.drop(columns=["age"]).columns
    if fold_plot == fold or fold_plot == "All":   # 3
        plot_pca_and_tsne(X_train_transformed, u, biomarker_columns, language)

    if calculate_shap:

        def full_predict(X_raw):
            """
            X_raw: numpy array или DataFrame исходных признаков (БЕЗ возраста)
            return: biological age predictions
            """

            # 2️⃣ transform train (без cluster)
            X_transformed = (pipeline[:-1].
                             transform(X_raw))

            #clusterer = pipeline.named_steps["cluster"]

            # 3️⃣ labels train
            #centers = clusterer.cluster_centers_
            #labels = clusterer.labels_


            #X_test_transformed = pipeline[:-1].transform(X_test_with_ages)


            clusterer.predict(X_transformed)

            test_membership = clusterer.membership_matrix_
            predictions = CMeansCBAEstimator.predict(test_membership)
            # 6️⃣ silhouette на test
            #test_silhouette_score = silhouette_score(X_test_transformed, test_labels)


            return predictions

        masker = shap.maskers.Independent(X_train_with_ages)

        explainer = shap.Explainer(
            full_predict,
            masker,
            feature_names=X_train_with_ages.columns
        )

        shap_values = explainer(X_test_with_ages)
        #shap.plots.waterfall(shap_values[0])

        correlations = pipeline.named_steps["corr_select"].get_correlations()
        cols = [c for c in shap_values.feature_names if c in correlations]

        plot_shap(shap_values, cols)






    """
    print(f"Fold {fold_idx + 1}: silhouette = {score:.4f}")
    """
    result = (r2, mae, mse, corr, predictions)
    return result

def plot_shap(shap_values, cols):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 8))  # ширина, высота
    shap.plots.bar(shap_values[:, cols], show=False)

    # bar(shap_values[:, cols]) #Диаграмма shap.plots.bar, отражающая результаты усреднения SHAP-значений
    plt.gcf().subplots_adjust(left=0.7)
    plt.tight_layout()
    plt.show()
    plt.figure(figsize=(12, 8))  # ширина, высота
    shap.plots.beeswarm(shap_values[:, cols], show=False)
    plt.gcf().subplots_adjust(left=0.7)

    plt.tight_layout()
    plt.show()


def pipeline_cycle_mst(high_correlation_features, X_train_with_ages, X_test_with_ages, is_complete_case_correlation, fold_plot, fold, language, min_valid_biomarkers_treshold):
    r2_list = []
    mae_list = []
    mse_list = []
    corr_list = []
    preds = []
    cutoff_scales = [0.01, 0.1, 0.5, 1]
     # 3

    for cutoff_scale in cutoff_scales:
        pipeline_mst = Pipeline(steps=[
            ("corr_select", cors.CorrelationSelector(high_correlation_features=high_correlation_features, method="spearman",
                                                     is_complete_case=is_complete_case_correlation, fold=fold, treshold=min_valid_biomarkers_treshold)),

            ("age_imputer", abi.AgeBinImputer(
                age_col="age",
                # features=features,
                bin_width=5
            )),
            #("iqr", op.IQRClipper(factor=1.5)),
            ("age_keeper", ak.AgeKeeper(age_col="age")),
            ("scaler", StandardScaler()),
            ("cluster", ca.MSTClusterer(cutoff_scale=cutoff_scale, k_edges=1, approximate=False))
        ])

        # Так правильно.
        preprocess = pipeline_mst[:-1]

        clusterer = pipeline_mst[-1]
        # 1️⃣ обучаем pipeline
        preprocess.fit(X_train_with_ages)

        # 2️⃣ transform train (без cluster)
        X_train_transformed = preprocess.transform(X_train_with_ages)

        #!!!! Must be fitted separately
        clusterer.fit(X_train_transformed)

        # 3️⃣ labels train
        labels = clusterer.labels_

        """
        if validation == ds.Validation.simple:
            clusters_number = KMeansCBAEstimator.input_interface()
            KMeansCBAEstimator.n_clusters = clusters_number
        else:
            pass
        """

        biomarker_columns = X_train_with_ages.drop(columns=["age"]).columns

        with_reduction = False
        if X_train_transformed.shape[1] == 3:
            n_components = 3
            with_reduction = False
        elif X_train_transformed.shape[1] == 2:
            n_components = 2
            with_reduction = False
        elif X_train_transformed.shape[1] >= 4:
            n_components = 3
            with_reduction = True
        if fold_plot == fold or fold_plot == "All":
            # 4️⃣ PCA (ТОЛЬКО для визуализации) #######################################################
            title1 = f"Train data (PCA, 3D)"
            visualizer = pc.Visualizer(n_components=n_components, with_reduction=with_reduction, columns=biomarker_columns, language=language, plot_every_n_folds=1, visualizer_type=VisualizerType.PCA)

            visualizer.fit(clusterer.model_.X_fit_)
            visualizer.plot_reduction(clusterer.model_.X_fit_, y=None, title=title1, gradient=False)

            title2 = f"Train data (t-SNE, 3D)"
            tsne_visualizer = pc.Visualizer(n_components=n_components, with_reduction=with_reduction, columns=biomarker_columns, language=language, plot_every_n_folds=1, visualizer_type=VisualizerType.TSNE)

            tsne_visualizer.fit(clusterer.model_.X_fit_)
            tsne_visualizer.plot_reduction(clusterer.model_.X_fit_, y=None, title=title2, gradient=False)

            visualizer2 = pc.Visualizer(n_components=n_components, with_reduction=with_reduction, columns=biomarker_columns, language=language, plot_every_n_folds=1, visualizer_type=VisualizerType.PCA)
            visualizer2.fit(clusterer.model_.X_fit_)

            visualizer2.plot_mst(clusterer.model_)

            tsne_visualizer2 = pc.Visualizer(n_components=n_components, with_reduction=with_reduction,
                                        columns=biomarker_columns, language=language, plot_every_n_folds=1,
                                        visualizer_type=VisualizerType.TSNE)
            tsne_visualizer2.fit(clusterer.model_.X_fit_)

            tsne_visualizer2.plot_mst(clusterer.model_)
            # pca = pca_complex.plot_pca(train_data_scaled, u, centers, False, None, False)


        ##########################################################################################

        #!!!
        MSTCBAEstimator = MSTClusterBiologicalAgeEstimator()

        # train_age
        age_train = pipeline_mst.named_steps["age_keeper"].get_age()

        X_test_transformed = pipeline_mst[:-1].transform(X_test_with_ages)
        # Only after transform X_test_with_ages
        age_test = pipeline_mst.named_steps["age_keeper"].get_age()

        MSTCBAEstimator.fit(clusterer.subgraphs, labels, X_train_transformed, age_train)


        #!!!
        edges = clusterer.predict(X_test_transformed)
        #!!!
        predictions = MSTCBAEstimator.predict(edges)
        #!!!

        print("\nCutoff_scale: {0}\n".format(cutoff_scale))



        r2, mae, mse, corr = MSTCBAEstimator.evaluate_on_test(predictions, age_test, language, "Minimal spanning tree")

        r2_list.append(r2)
        mae_list.append(mae)
        mse_list.append(mse)
        corr_list.append(corr)
        preds.append(predictions)

    print(r2_list)
    print(mae_list)
    print(mse_list)
    print(corr_list)
    print(preds)
    best_index = np.argmin(mae_list)

    def full_predict(X_raw):

        #X_raw: numpy array или DataFrame исходных признаков (БЕЗ возраста)
        #return: biological age predictions


        # 2️⃣ transform train (без cluster)
        X_transformed = (pipeline_mst[:-1].
                         transform(X_raw))

        # clusterer = pipeline.named_steps["cluster"]

        # 3️⃣ labels train
        # centers = clusterer.cluster_centers_
        # labels = clusterer.labels_

        # X_test_transformed = pipeline[:-1].transform(X_test_with_ages)

        edges = clusterer.predict(X_transformed)

        # 6️⃣ silhouette на test
        # test_silhouette_score = silhouette_score(X_test_transformed, test_labels)

        predictions = MSTCBAEstimator.predict(edges)

        return predictions

    """
    import shap

    # explainer = shap.KernelExplainer(
    #    full_predict,
    #    X_train_with_ages
    # )
    masker = shap.maskers.Independent(X_train_with_ages)

    explainer = shap.Explainer(
        full_predict,
        masker,
        feature_names=X_train_with_ages.columns
    )

    shap_values = explainer(X_test_with_ages)
    # shap.plots.waterfall(shap_values[0])

    correlations = pipeline.named_steps["corr_select"].get_correlations()
    cols = [c for c in shap_values.feature_names if c in correlations]

    plot_shap(shap_values, cols)
    """





    """
    if len(test_labels) ==
    len(test_labels_handle):
        print("Equals!")
        for i in range(0, len(test_labels), 1):
            if test_labels[i] != test_labels_handle[i]:
                print("Not equals")
                break
    """
    # KMeansCBAEstimator.predict()

    # train_labels = pipeline[-1].predict(X_train_transformed)


    # 5️⃣ 3D plot


    # 6️⃣ silhouette на test
    # labels = pipeline.predict(test_df)

    """
    score = silhouette_score(X_test_transformed, test_labels)
    scores.append(score)

    print(f"Fold {fold_idx + 1}: silhouette = {score:.4f}")
    """

    print("Best cutoff_scale {0}".format(cutoff_scales[best_index]))
    r2 = r2_list[best_index]
    mae = mae_list[best_index]
    mse = mse_list[best_index]
    corr = corr_list[best_index]
    preds = preds[best_index]
    #!!!
    return r2, mae, mse, corr, predictions
    #return None

def pipeline_cycle_nearest_vector(high_correlation_features, X_train_with_ages, X_test_with_ages, is_complete_case_correlation, fold="Simple",language="english", min_valid_biomarkers_treshold=0.75):




    pipeline_nearest_vector = Pipeline(steps=[
        ("corr_select", cors.CorrelationSelector(high_correlation_features=high_correlation_features, method="spearman",
                                                 is_complete_case=is_complete_case_correlation, fold=fold, treshold=min_valid_biomarkers_treshold)),

        ("age_imputer", abi.AgeBinImputer(
            age_col="age",
            # features=features,
            bin_width=5
        )),
        #("iqr", op.IQRClipper(factor=1.5)),
        ("age_keeper", ak.AgeKeeper(age_col="age")),
        ("scaler", StandardScaler()),
    ])

    # 1️⃣ обучаем pipeline
    pipeline_nearest_vector.fit(X_train_with_ages)

    # 2️⃣ transform train (без cluster)
    X_train_transformed = pipeline_nearest_vector.transform(X_train_with_ages)




    """
    if validation == ds.Validation.simple:
        clusters_number = KMeansCBAEstimator.input_interface()
        KMeansCBAEstimator.n_clusters = clusters_number
    else:
        pass
    """






    # train_age
    age_train = pipeline_nearest_vector.named_steps["age_keeper"].get_age()

    X_test_transformed = pipeline_nearest_vector.transform(X_test_with_ages)
    # Only after transform X_test_with_ages
    age_test = pipeline_nearest_vector.named_steps["age_keeper"].get_age()


    # !!!
    NVBAEstimator = NearestVectorBiologicalAgeEstimator(smoothy=False)
    #!!!
    NVBAEstimator.fit(X_train_transformed, age_train)
    #!!!
    predictions = NVBAEstimator.predict(X_test_transformed)
    #!!!
    r2, mae, mse, corr = NVBAEstimator.evaluate_on_test(predictions, age_test, language, "Nearest vector")





    """
    if len(test_labels) ==
    len(test_labels_handle):
        print("Equals!")
        for i in range(0, len(test_labels), 1):
            if test_labels[i] != test_labels_handle[i]:
                print("Not equals")
                break
    """
    # KMeansCBAEstimator.predict()

    # train_labels = pipeline[-1].predict(X_train_transformed)


    # 5️⃣ 3D plot


    # 6️⃣ silhouette на test
    # labels = pipeline.predict(test_df)

    """
    score = silhouette_score(X_test_transformed, test_labels)
    scores.append(score)

    print(f"Fold {fold_idx + 1}: silhouette = {score:.4f}")
    """

    #!!!
    return r2, mae, mse, corr, predictions



def pipeline_cycle_gmdh(high_correlation_features, X_train_with_ages, X_test_with_ages, is_complete_case_correlation, fold="Simple", language="english", min_valid_biomarkers_treshold=0.75):
    pipeline_gmdh = Pipeline(steps=[
        ("corr_select", cors.CorrelationSelector(high_correlation_features=high_correlation_features, method="spearman",
                                                 is_complete_case=is_complete_case_correlation, fold=fold,treshold=min_valid_biomarkers_treshold)),

        ("age_imputer", abi.AgeBinImputer(
            age_col="age",
            # features=features,
            bin_width=5
        )),
        #("iqr", op.IQRClipper(factor=1.5)),
        ("age_keeper", ak.AgeKeeper(age_col="age")),
        ("scaler", StandardScaler()),
    ])


    from gmdhpy.gmdh import MultilayerGMDH
    # 1️⃣ обучаем pipeline
    pipeline_gmdh.fit(X_train_with_ages)

    # 2️⃣ transform train (без cluster)
    X_train_transformed = pipeline_gmdh.transform(X_train_with_ages)

    """
    if validation == ds.Validation.simple:
        clusters_number = KMeansCBAEstimator.input_interface()
        KMeansCBAEstimator.n_clusters = clusters_number
    else:
        pass
    """

    # train_age
    age_train = pipeline_gmdh.named_steps["age_keeper"].get_age()

    X_test_transformed = pipeline_gmdh.transform(X_test_with_ages)
    # Only after transform X_test_with_ages
    age_test = pipeline_gmdh.named_steps["age_keeper"].get_age()

    # 3. Initialize and train the GMDH model
    model = MultilayerGMDH() # The 'gmdh' library offers a Regressor class
    model.fit(X_train_transformed, age_train)

    # 4. Make predictions
    predictions = model.predict(X_test_transformed)


    #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    NVCBAEstimator = NearestVectorBiologicalAgeEstimator()

    r2, mae, mse, corr = NVCBAEstimator.evaluate_on_test(predictions, age_test, language, "GMDH")


    """
    if len(test_labels) ==
    len(test_labels_handle):
        print("Equals!")
        for i in range(0, len(test_labels), 1):
            if test_labels[i] != test_labels_handle[i]:
                print("Not equals")
                break
    """
    # KMeansCBAEstimator.predict()

    # train_labels = pipeline[-1].predict(X_train_transformed)

    # 5️⃣ 3D plot

    # 6️⃣ silhouette на test
    # labels = pipeline.predict(test_df)

    """
    score = silhouette_score(X_test_transformed, test_labels)
    scores.append(score)

    print(f"Fold {fold_idx + 1}: silhouette = {score:.4f}")
    """

    # !!!
    return r2, mae, mse, corr, predictions


def pipeline_cycle_mean_by_age_group_with_bottleneck(high_correlation_features, X_train_with_ages, X_test_with_ages, is_complete_case_correlation, fold="Simple",language="english", min_valid_biomarkers_treshold=0.75):




    pipeline_nearest_vector = Pipeline(steps=[
        ("corr_select", cors.CorrelationSelector(high_correlation_features=high_correlation_features, method="spearman",
                                                 is_complete_case=is_complete_case_correlation, fold=fold, treshold=min_valid_biomarkers_treshold)),

        ("age_imputer", abi.AgeBinImputer(
            age_col="age",
            # features=features,
            bin_width=5
        )),
        #("iqr", op.IQRClipper(factor=1.5)),
        ("age_keeper", ak.AgeKeeper(age_col="age")),
        ("scaler", StandardScaler()),
    ])

    # 1️⃣ обучаем pipeline
    pipeline_nearest_vector.fit(X_train_with_ages)

    # 2️⃣ transform train (без cluster)
    X_train_transformed = pipeline_nearest_vector.transform(X_train_with_ages)




    """
    if validation == ds.Validation.simple:
        clusters_number = KMeansCBAEstimator.input_interface()
        KMeansCBAEstimator.n_clusters = clusters_number
    else:
        pass
    """






    # train_age
    age_train = pipeline_nearest_vector.named_steps["age_keeper"].get_age()

    X_test_transformed = pipeline_nearest_vector.transform(X_test_with_ages)
    # Only after transform X_test_with_ages
    age_test = pipeline_nearest_vector.named_steps["age_keeper"].get_age()


    # !!!
    MBAGBBAEstimator = MeanByAgeGroupsBottleneckEstimator()
    #!!!
    MBAGBBAEstimator.fit(X_train_transformed, age_train)
    #!!!
    predictions = MBAGBBAEstimator.predict(X_test_transformed)
    #!!!
    r2, mae, mse, corr = MBAGBBAEstimator.evaluate_on_test(predictions, age_test, language, "MBAG bottleneck")





    """
    if len(test_labels) ==
    len(test_labels_handle):
        print("Equals!")
        for i in range(0, len(test_labels), 1):
            if test_labels[i] != test_labels_handle[i]:
                print("Not equals")
                break
    """
    # KMeansCBAEstimator.predict()

    # train_labels = pipeline[-1].predict(X_train_transformed)


    # 5️⃣ 3D plot


    # 6️⃣ silhouette на test
    # labels = pipeline.predict(test_df)

    """
    score = silhouette_score(X_test_transformed, test_labels)
    scores.append(score)

    print(f"Fold {fold_idx + 1}: silhouette = {score:.4f}")
    """

    #!!!
    return r2, mae, mse, corr, predictions


def translate_dataframe_to_language(provider,version,type_, language, df=None, high_correl=None):
    dataframe_result = None
    high_correl_result = None

    if language == "ukrainian" and provider == di.Provider.GERONTOLOGY and version == di.GERONTOLOGY.NEW and type_ == di.DatasetType.Bones:
        my_dict = dict(zip(features.gerontology_bones_all, features.gerontology_bones_all_ukrainian))

        if df is not None:
            dataframe = df.rename(
            columns=my_dict)
            dataframe_result = dataframe

        if high_correl is not None:
            high_correl_translated = []
            for correl in high_correl:
                high_correl_translated.append(my_dict[correl])
            high_correl_result = high_correl_translated
        return dataframe_result, high_correl_result

    elif language == "ukrainian" and provider == di.Provider.NHANES and version == di.NHANES.NHANES2021_2023 and type_ == di.DatasetType.Laboratory:
        my_dict = dict(zip(features.NHANES_NHANES2021_2023_laboratory_selected,
                           features.NHANES_NHANES2021_2023_laboratory_selected_ukrainian))

        if df is not None:
            dataframe = df.rename(
                columns=my_dict)
            dataframe_result = dataframe

        if high_correl is not None:
            high_correl_translated = []
            for correl in high_correl:
                high_correl_translated.append(my_dict[correl])
            high_correl_result = high_correl_translated
        return dataframe_result, high_correl_result
    else:
        return df, high_correl

def remove_rows(df, features, min_valid_biomarkers_treshold):

    # X = X[cols]  # Міняються місцями стовпці, хоча і співпадають train та test

    missing_fraction = df.isna().mean()  # Mean of True values
    print("До видалення пропусків")
    print(len(df.columns))
    print(missing_fraction)
    print(df.groupby(df.isna().sum(axis=1))['age'].describe())
    row_missing_structure = df.isna().sum(axis=1).value_counts().sort_index()
    print(row_missing_structure)

    # До 1314, після 1314 для 8 біомаркерів
    import math

    thresh = math.ceil(min_valid_biomarkers_treshold * len(features))

    mask = df[features].notna().sum(axis=1) < thresh

    # Індекси рядків, які будуть видалені
    rows_to_drop = df.index[mask]

    # Видалення
    df = df.drop(index=rows_to_drop)
    # X = X.dropna(subset=self.selected_features_, thresh=math.ceil(self.tresh*len(self.selected_features_)))  #  Используется в pandas для удаления строк из DataFrame,
    print("Після видалення пропусків")
    missing_fraction = df.isna().mean()  # Mean of True values
    print(missing_fraction)
    row_missing_structure = df.isna().sum(axis=1).value_counts().sort_index()
    print(df.groupby(df.isna().sum(axis=1))[
              'age'].describe())  # X.isna().sum(axis=1) Counts missing values in each row.
    print(row_missing_structure)

    # axis=1 forces horizontal counting.
    # Returns a sequence of integers.
    # .groupby(...)Groups rows by their missing count.Example groups: "0 missing", "1 missing".
    # ['age']Isolates the target column for analysis..
    # describe()  Generates summary statistics for each group.Includes count, mean, std, and percentiles.


    return df
if __name__ == '__main__':
    language = "ukrainian"  # english ukrainian

    provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold, outliers_removal = cs.case_3() #3   8



    # Fill empty
    dataframe, method = fe.load_and_drop_dataset(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=min_valid_biomarkers_treshold, imputing_method=di.ImputingMethod.mean, language=language)
    high_correlation_features = 4  #4 must  5   10 Select for each dataset for each validation (fold)
    #high_correlation_features = ['Glycohemoglobin (%)', 'Fasting Glucose (mmol/L)', 'Blood Urea Nitrogen (mg/dL)',  'DHEAS (µg/dL)', 'Follicle Stimulating Hormone (mIU/mL)', 'Luteinizing Hormone (mIU/mL)'] #Можливо взяти с-reactive protein male
    high_correlation_features = ['Anti-Mullerian hormone (pmol/L)', 'Follicle Stimulating Hormone (mIU/mL)', 'Estradiol (pg/mL)', 'DHEAS (µg/dL)', 'Androstenedione (ng/dL)', 'Progesterone (nmol/L)',  'Blood Urea Nitrogen (mg/dL)', 'Glycohemoglobin (%)', 'Luteinizing Hormone (mIU/mL)', 'Estrone Sulfate (pg/mL)' ] # 8 біомаркерівМожливо взяти с-reactive protein female

    fold_plot = None # What fold to plot PCA and TSNA 5 (1,2,3,4,5, "All", "Simple")
    calculate_only_fold_plot = False
    is_complete_case_correlation = False
    calculate_shap = False


    outliers_removal_method = di.OutliersRemovalMethod.Without

    _, high_correlation_features = translate_dataframe_to_language(provider,version,type_,language, None, high_correlation_features)
    #dataframe, method = fe.load_and_drop_dataset(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=8, imputing_method=di.ImputingMethod.mean)
    #fe.create_filled(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=6, imputing_method=di.ImputingMethod.mean)

    valid = ds.Validation.both  #Correlation table for validation both and MachineLearningType.only_correlation_info for this number of high correl is not important
    machine_learning_type = MachineLearningType.k_means_clustering
    #splitter = ds.DatasetSplitter(validation=valid)
    #folds = splitter.split(dataframe, RANDOM_STATE=42, bin_left_bound=15, bin_right_bound=95)

    #print("ROWS after k_means: {0}".format(dataframe.shape[0]))
    info_about_dataset = provider.name+"_"+version.name+"_"+type_.name+"_"+sex.name # Variable
                                                                                    # for different machine learning
                                                                                    # methods pipelines
                                                                                    # to correlation selector

    #Add SHAP to mst
    ""
    """
    scores = cross_val_score(
        pipeline,
        dataframe,
        y=dataframe["age"],  # df СОДЕРЖИТ age
        scoring="silhouette",
        cv=cv
    )
    """
    #cluster_biological_age_estimator = KMeansClusterBiologicalAgeEstimator(folds=copy.deepcopy(folds), validation=valid)


    # NUMERIC_COLS = train_df.columns.tolist()
    """[
        "alp", "creat_umol", "glucose_mmol",
        "hdl", "ldl", "trig", "totchol"
    ]"""





    results = []

    scores = []


    bin_width = 5
    age_min = 15
    age_max = 95 #See in MAE estimator of kmeans
    c_means_m = 2.0

    #features = dataframe.columns.tolist()
















    #pca_visualizer = pc.PCAVisualizer(n_components=3, plot_every_n_folds=1)

    simple_corrs_dictionary = None #Dictionary with simple validation correlations
    cross_corrs_dictionary = {}    #Dictionary with cross validation correlations for each fold

    if valid == ds.Validation.simple or valid == ds.Validation.both:

        print("\nSimple validation!\n")

        # Calculate only if true flag
        if ((calculate_only_fold_plot == True) and fold_plot == "Simple") or ((calculate_only_fold_plot == True) and fold_plot == "All") or calculate_only_fold_plot == False:

            splitter = ds.StratifiedSplitter()

            X_train, X_test, ages_train, ages_test = splitter.run_simple_split(dataframe, RANDOM_STATE=42, bin_width=bin_width, bin_left_bound=age_min, bin_right_bound=age_max)

            if outliers_removal_method == di.OutliersRemovalMethod.IQR_before_pipeline:

                import outliers_processing as op
                mask = op.IQR(X_train)                 ###Only for train dataset ###
                train_X_Y = pd.concat([ages_train, X_train], axis=1)[mask]      #X train with ages

            else:
                train_X_Y = pd.concat([ages_train, X_train], axis=1)
            ############################################################################################################

            test_X_Y = pd.concat([ages_test, X_test], axis=1)               #X test with ages

            train_X_Y = train_X_Y.sort_index()
            train_X_Y.reset_index(drop=True, inplace=True)
            test_X_Y = test_X_Y.sort_index()
            test_X_Y.reset_index(drop=True, inplace=True)

            print("TRAIN ROWS BEFORE PIPELINE (CORRELATION SELECTOR) AFTER OUTLIERS REMOVER: {0}".format(train_X_Y.shape[0]))

            """
            dataframe_train_without_age = train_X_Y.drop(columns=["age"])
            count_train = dataframe_train_without_age.notna().all(axis=1).sum()
            dataframe_test_without_age = test_X_Y.drop(columns=["age"])
            count_test = dataframe_test_without_age.notna().all(axis=1).sum()
            
            print(r"Full rows train {0}, test {1}".format(count_train, count_test))
            """
            #features = train_X_Y.drop(columns=["age"]).columns.tolist()


            #if machine_learning_type == MachineLearningType.only_correlation_info or calculate_shap==True:
            #    pass
            simple_corrs_dictionary, features, train_X_Y, test_X_Y = get_correlations_info(high_correlation_features=high_correlation_features, train_X_Y=train_X_Y, test_X_Y=test_X_Y, fold="Simple",language=language,
                                                    calculate_shap=False)

            # 🔑 ВОЗВРАЩАЕМ age + отобранные биомаркеры
            high_correlation_features = features
            train_X_Y = remove_rows(train_X_Y, high_correlation_features, min_valid_biomarkers_treshold)
            test_X_Y = remove_rows(test_X_Y, high_correlation_features, min_valid_biomarkers_treshold)



            ######!!!!!!!!!!!! SHAP !!!!!!!!!!!!!!!!!
            if machine_learning_type == MachineLearningType.k_means_clustering:
                pipeline_cycle_kmeans(high_correlation_features=features,
                                      X_train_with_ages=train_X_Y,
                                      X_test_with_ages=test_X_Y,
                                      is_complete_case_correlation=is_complete_case_correlation,
                                      fold_plot=fold_plot,
                                      fold="Simple",
                                      language=language,
                                      calculate_shap=calculate_shap)
            elif machine_learning_type == MachineLearningType.c_means_clustering:
                pipeline_cycle_cmeans(high_correlation_features=features,
                                      X_train_with_ages=train_X_Y,
                                      X_test_with_ages=test_X_Y,
                                      is_complete_case_correlation=is_complete_case_correlation,
                                      fold_plot=fold_plot,
                                      fold="Simple",
                                      language=language,
                                      calculate_shap=calculate_shap,
                                      c_means_m=c_means_m)
            elif machine_learning_type == MachineLearningType.mst_clustering:
                pipeline_cycle_mst(high_correlation_features=features,
                                   X_train_with_ages=train_X_Y,
                                   X_test_with_ages=test_X_Y,
                                   is_complete_case_correlation=is_complete_case_correlation,
                                   fold_plot=fold_plot,
                                   fold="Simple",
                                   language=language)
            elif machine_learning_type == MachineLearningType.nearest_vector:
                pipeline_cycle_nearest_vector(high_correlation_features=features, X_train_with_ages=train_X_Y, X_test_with_ages=test_X_Y, is_complete_case_correlation=is_complete_case_correlation, fold="Simple", language=language)
            elif machine_learning_type == MachineLearningType.gmdh:
                pipeline_cycle_gmdh(high_correlation_features=features, X_train_with_ages=train_X_Y, X_test_with_ages=test_X_Y, is_complete_case_correlation=is_complete_case_correlation, fold="Simple", language=language)

            elif machine_learning_type == MachineLearningType.mean_by_age_groups_with_bottleneck:
                r2, mae, mse, corr, preds = pipeline_cycle_mean_by_age_group_with_bottleneck(high_correlation_features=features, X_train_with_ages=train_X_Y,
                                                                 X_test_with_ages=test_X_Y,
                                    is_complete_case_correlation=is_complete_case_correlation, fold="Simple", language=language)

    if valid == ds.Validation.cross_validation or valid == ds.Validation.both:

        cv = ds.AgeStratifiedKFold(
            n_splits=5,
            bin_width=bin_width,
            age_min=age_min,
            age_max=age_max,
            random_state=42
        )

        maes = []
        correlations = []
        r2_scores_list = []



        for fold_idx, (train_idx, test_idx) in enumerate(
                cv.split(dataframe, y=dataframe["age"]), start = 1
        ):

            print("\nFold {0}\n".format(fold_idx))

            # Calculate only if true flag
            if ((calculate_only_fold_plot == True) and fold_plot == fold_idx) or ((calculate_only_fold_plot == True) and fold_plot == "All") or calculate_only_fold_plot==False:

                X_train_with_ages = dataframe.iloc[train_idx]

                X_train = X_train_with_ages.drop(columns=["age"])

                if outliers_removal_method == di.OutliersRemovalMethod.IQR_before_pipeline:

                    import outliers_processing as op

                    mask = op.IQR(X_train)  ###Only for train dataset ###
                    X_train_with_ages = X_train_with_ages[mask]
                else:
                    X_train_with_ages = X_train_with_ages


                #######################################################################

                print("TRAIN ROWS BEFORE PIPELINE (CORRELATION SELECTOR) AFTER OUTLIERS REMOVER: {0}".format(X_train_with_ages.shape[0]))

                X_test_with_ages = dataframe.iloc[test_idx]

                X_train_with_ages = X_train_with_ages.sort_index()
                X_train_with_ages.reset_index(drop=True, inplace=True)
                X_test_with_ages = X_test_with_ages.sort_index()
                X_test_with_ages.reset_index(drop=True, inplace=True)

                result = None

                features = X_train_with_ages.drop(columns=["age"]).columns.tolist()

                if machine_learning_type == MachineLearningType.only_correlation_info or calculate_shap == True:
                    cross_corrs_dictionary[fold_idx], features = get_correlations_info(
                        high_correlation_features=high_correlation_features, train_X_Y=X_train_with_ages, fold=fold_idx,
                        language=language,
                        calculate_shap=False)


                    # 🔑 ВОЗВРАЩАЕМ age + отобранные биомаркеры
                high_correlation_features = features
                train_X_Y = remove_rows(X_train_with_ages, high_correlation_features, min_valid_biomarkers_treshold)
                test_X_Y = remove_rows(X_test_with_ages, high_correlation_features, min_valid_biomarkers_treshold)


                if machine_learning_type == MachineLearningType.k_means_clustering:
                    result =  pipeline_cycle_kmeans(high_correlation_features=high_correlation_features,
                                                    X_train_with_ages=X_train_with_ages,
                                                    X_test_with_ages=X_test_with_ages,
                                                    is_complete_case_correlation=is_complete_case_correlation,
                                                    fold_plot=fold_plot,
                                                    fold=fold_idx,
                                                    language=language,
                                                    calculate_shap=calculate_shap
                                                )
                elif machine_learning_type == MachineLearningType.c_means_clustering:
                    result =  pipeline_cycle_cmeans(high_correlation_features=high_correlation_features,
                                                    X_train_with_ages=X_train_with_ages,
                                                    X_test_with_ages=X_test_with_ages,
                                                    is_complete_case_correlation=is_complete_case_correlation,
                                                    fold_plot=fold_plot,
                                                    fold=fold_idx,
                                                    language=language,
                                                    calculate_shap=calculate_shap,
                                                    c_means_m=c_means_m
                                                    )
                elif machine_learning_type == MachineLearningType.mst_clustering:
                    #!!!
                    result = pipeline_cycle_mst(high_correlation_features=high_correlation_features,
                                                X_train_with_ages=X_train_with_ages,
                                                X_test_with_ages=X_test_with_ages,
                                                is_complete_case_correlation=is_complete_case_correlation,
                                                fold_plot=fold_plot,
                                                fold=fold_idx,
                                                language=language
                                                )
                    #pipeline_cycle_mst(pipeline_mst, X_train_with_ages, X_test_with_ages,
                    #                                                  valid, counter)
                #Warning below number of high correlation features
                elif machine_learning_type == MachineLearningType.nearest_vector:
                    pipeline_cycle_nearest_vector( high_correlation_features=high_correlation_features, X_train_with_ages=train_X_Y,
                        X_test_with_ages=test_X_Y,
                        is_complete_case_correlation=is_complete_case_correlation, fold="Simple", language=language
                        )

                elif machine_learning_type == MachineLearningType.gmdh:
                    r2, mae, mse, corr, preds = pipeline_cycle_gmdh(X_train_with_ages, X_test_with_ages, is_complete_case_correlation, fold=fold_idx, language=language
                                                    )

                elif machine_learning_type == MachineLearningType.mean_by_age_groups_with_bottleneck:
                    r2, mae, mse, corr, preds = pipeline_cycle_mean_by_age_group_with_bottleneck(
                        high_correlation_features=high_correlation_features, X_train_with_ages=train_X_Y,
                        X_test_with_ages=test_X_Y,
                        is_complete_case_correlation=is_complete_case_correlation, fold="Simple", language=language
                        )
                # 4. оценка
                if result is not None:
                #!!!
                    preds = np.array(result[4])



                #!!!
                    maes.append(result[1])

                # corr = np.corrcoef(preds, y_test)[0, 1]
                #!!!
                    correlations.append(result[3])

                # r2 = r2_score(y_test, preds)
                #!!!
                    r2_scores_list.append(result[0])


        if machine_learning_type != MachineLearningType.only_correlation_info:
            print("MAE по фолдам:", maes)
            print("Середній MAE:", np.mean(maes))
            print("Середня кореляція:", np.mean(correlations))
            print("Середній R2:", np.mean(r2_scores_list))

    ############### Create results table with correlations for both validation ###############
    if valid == ds.Validation.both and machine_learning_type == MachineLearningType.only_correlation_info:
        table_results = []
        for key in simple_corrs_dictionary.keys():
            simple_row = simple_corrs_dictionary[key]
            table_results.append(simple_row)

            for fold_idx in cross_corrs_dictionary.keys():
                cross_row = cross_corrs_dictionary[fold_idx][key]
                #cross_row[fold_idx][key]["Biomarker"] = ""
                table_results.append(cross_row)

        table = pd.DataFrame(table_results)
        # print(table)
        table.to_excel(f"correlation_table_{info_about_dataset}_all.xlsx", index=False)

    ##########################################################################################
    """ Цей шматок коду для роботи з словником фолдів
        for key, fold in folds.items():
            train_date = fold[f.Fold.train_data]
            train_ages = fold[f.Fold.train_ages]
    
            train_ages_data = pd.concat([train_ages, train_date], axis=1)
    
            val_data  = fold[f.Fold.test_data]
            val_ages = fold[f.Fold.test_ages]
    
            val_ages_data = pd.concat([val_ages, val_data], axis=1)
    """

            #pipeline.fit(train_ages_data)

            # transform + clustering
            #val_transformed = pipeline[:-1].transform(val_ages_data)
            #labels = pipeline[-1].predict(val_transformed)

        #results.append({
        #    "fold": key,
        #    "labels": labels
        #})


    """Цей кусок коду для пояснення в дисертації
            
            # 1. імпутація (FIT на train) transform на train and test
    
            #train_ages_df_imputed = imputer.fit_transform(train_ages_df)
            #val_ages_df_imputed = imputer.transform(val_ages_df)
    
            # Drop робиться автоматично в pipeline drop_age
            #train_df_imputed = train_ages_df_imputed.drop("age", axis='columns')
            # Drop робиться автоматично в pipeline drop_age
            #val_df_imputed = val_ages_df_imputed.drop("age", axis="columns")
    
            # 2. масштабування
            #scaler = StandardScaler()
            #scaler.fit(train_ages_df_imputed[NUMERIC_COLS])
    
            #X_train_scaled = scaler.transform(train_ages_df_imputed[NUMERIC_COLS])
            #X_val_scaled = scaler.transform(val_ages_df_imputed[NUMERIC_COLS])
    """


    """
            # 3. кластеризація
            kmeans = KMeans(n_clusters=k, random_state=42)
            kmeans.fit(X_train)
    
            val_clusters = kmeans.predict(X_val)
    
            # 4. оцінка
            score = silhouette_score(X_val, val_clusters)
            results.append(score)
    
        filled_empty = fe.fill_empty(dataframe, method)
        filled_type = method.name
    
        fe.print_title(filled_empty, sex.name, TitleStatus.after.name)
        print_dataset(filled_empty)
        dataframe = ppdl.load_dataset(provider, version, type_, sex, di.ImputingMethod.default,  is_hight_correlated_with_age)
        print(dataframe)
    
    
        \
    
    """

    #cluster_biological_age_estimator = CMeansClusterBiologicalAgeEstimator(dataframe=dataframe, validation=Validation.simple, m=2.0)
    cluster_biological_age_estimator._scale_data()
    cluster_biological_age_estimator._process()

    cluster_biological_age_estimator = CMeansClusterBiologicalAgeEstimator(folds=copy.deepcopy(folds), validation=valid)
    cluster_biological_age_estimator._scale_data()
    cluster_biological_age_estimator._process()
    #pc.plot_pca_cumulative(cluster_biological_age_estimator.dataframe)
    #cluster_biological_age_estimator._prepare_validation_split()
    """
        def _train_clustering_model(self):

            if self.clustering_type == ClusteringType.k_means:
                self._train_kmeans()

            elif self.clustering_type == ClusteringType.c_means:
                self._train_cmeans()
        """
    #clusterAnalysis = ca.ClusterAnalysis()
    # clusterAnalysis.elbow(scaled, range(1,11))

    # centers, labels =clusterAnalysis.kmeans_clustering(scaled, 2)

    # C-means
    # centers_c, membership = clusterAnalysis.cmeans_clustering(scaled, 2)

    # pca = pc.pca(dataframe, 3)
    #pc.plot_pca(scaled)
    # pc.plot_pca(dataframe, labels, centers)
    # pc.plot_pca(dataframe, membership, centers_c, False, None, False)


    """
        ClAnalysisMale = ClusterAnalysis(r'datasets/gemogramma_filled_empty_by_polynomial_method_3.xlsx', 'Male')
        # ClAnalysisMale.ages_distribution()
        # ClAnalysisMale.scale()
        # ClAnalysisMale.plot_pca(ClAnalysisMale.train_data_selected_features_set_scaled)
        # ClAnalysisMale.elbow()
        # ClAnalysisMale.kmeans_clustering_factory()
        # ClAnalysisMale.cmeans_factory()

        input = ("")

        # print(ClAnalysis.train_data_selected_features_set_scaled)
        # ClAnalysisMale.minimal_spanning_tree_clustering()

        # ClAnalysisFemale = ClusterAnalysis(r'datasets/gemogramma_filled_empty_by_polynomial_method_3.xlsx', 'Female')
        # ClAnalysisFemale.ages_distribution()
        # ClAnalysisFemale.scale()
        # ClAnalysisFemale.plot_pca(ClAnalysisFemale.train_data_selected_features_set_scaled)
        # ClAnalysisFemale.elbow()
        # ClAnalysisFemale.kmeans_clustering_factory()
        # ClAnalysisFemale.cmeans_factory()

        # ClAnalysis.kmeans_clustering()

        # ClAnalysis.biological_age((24.1, 391, 78, 9.7, 14.4, 15.7, 0.45, 149, 66.4,	5.13, 8, 29.9, 3.7, 0.218, 226, 5))
        """

    #test_2()

    #dataframe = load_biomarkers_dataset(path_to_dataset, version, type, sex, True)
    #ClAnalysisGematologyMale = ClusterAnalysis(dataframe)


    #ClAnalysisGematologyMale.ages_distribution()
    #ClAnalysisGematologyMale.scale()
    #pc.plot_pca(ClAnalysisGematologyMale.train_data_scaled)
    #ClAnalysisMale.elbow()
    #ClAnalysisGematologyMale.kmeans_clustering_factory()
    #ClAnalysisGematologyMale.cmeans_factory()


    #ClAnalysisBonesFemale = ClusterAnalysis(path_to_bones_dataset, Sex.Female,
    #                                        None, Dataset.Bones)
    #ClAnalysisBonesFemale.scale()
    #pc.plot_pca(ClAnalysisBonesFemale.train_data_scaled)
    #ClAnalysisMale.elbow()
    #ClAnalysisMale.kmeans_clustering_factory()
    #ClAnalysisMale.cmeans_factory()



    #ClAnalysisNHANESBiochemistry = ClusterAnalysis(path_to_NHANES_biochemistry, ie.NHANES.NHANES3_HDTrain, ie.Sex.Male, None, ie.DatasetType.Biochemistry)
    #ClAnalysisFemale = ClusterAnalysis(r'datasets/gemogramma_filled_empty_by_polynomial_method_3.xlsx', 'Female')
    #ClAnalysisFemale.ages_distribution()
    #ClAnalysisFemale.scale()
    #pc.plot_pca(ClAnalysisNHANESBiochemistry.train_data_scaled)
    #ClAnalysisFemale.elbow()
    #ClAnalysisNHANESBiochemistry.kmeans_clustering_factory()
    #ClAnalysisNHANESBiochemistry.cmeans_factory()

    #ClAnalysis.kmeans_clustering()

    #ClAnalysis.biological_age((24.1, 391, 78, 9.7, 14.4, 15.7, 0.45, 149, 66.4,	5.13, 8, 29.9, 3.7, 0.218, 226, 5))










    """from sklearn import datasets
    wine_data = datasets.load_wine(as_frame=True)"""
    #

    """
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    
    # load dataset into Pandas data
    df = pd.read_csv(url, names=['sepal length','sepal width','petal length','petal width','target'])"""

    #Dataset


















    """
    df = wine_data.data
    print(df)
    
    print(df.shape)
    print(df.info())
    
    
    X = np.array([[0,0],
                  [1,1],
                  [2,2],
                  [3,3],
                  [4,4]])
    
    
    
    
    
    print(std_scaler.mean_)
    print(std_scaler.transform(X))
    
    print(scaled_df)
    """

