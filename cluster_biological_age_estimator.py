from collections import defaultdict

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
import pca_complex
import scaler as sc
import pca_complex as pc
import features_determinator as fd
import dataset_info as ie

from sklearn import datasets
from scipy.spatial import distance
from scipy.stats import pearsonr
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
class ClusteringType(e.Enum):
    k_means = 1
    c_means = 2
    mst = 3
    agglomerative = 4




import fold as f
import age_bin_imputer as abi
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import drop_columns as dc
import pca_complex as pc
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
import networkx as nx
from scipy.spatial.distance import pdist, squareform
import t_sne as tsne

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




    def evaluate_on_test(self, predictions, test_ages, return_preds=False):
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

        # corr, _ = pearsonr(labels_np.flatten(), preds_np.flatten())  # Flatten для векторів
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
    def __init__(self, n_clusters=5):
        #super().__init__(folds=folds, validation=validation)
        super().__init__()

        self.n_clusters = n_clusters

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

                - dictionary with indexes of persons in each cluster from
                    example {0: [1, 3, 5], 1: [0, 4], 2: [2, 6]}
        """
        unique_clusters = np.unique(labels) # List of unique clusters, example [0, 1, 2]

        # Create a dictionary with an empty list for each unique class. It's correct variant
        indexes_of_persons_in_each_cluster = {key: [] for key in unique_clusters}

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
        indexes_of_persons_in_each_cluster = self.indexes_of_persons_of_each_cluster(labels)
        print(indexes_of_persons_in_each_cluster)

        dictionary_of_biological_age_for_each_cluster = {}

        for cluster_number in indexes_of_persons_in_each_cluster.keys():

            summ = 0

            persons_indexes_in_cluster = indexes_of_persons_in_each_cluster[cluster_number]

            for person_index in persons_indexes_in_cluster:
                # summ += ages_train_dataframe['Age'].values[person_index]
                #summ += ages_train_dataframe.values[person_index]
                summ += ages_train_dataframe[person_index]

            summ = summ / len(persons_indexes_in_cluster)

            dictionary_of_biological_age_for_each_cluster[cluster_number] = summ

        return dictionary_of_biological_age_for_each_cluster


    def fit(self, y, labels):
        """This method finds clusters biological age by ages dataframe and labels of persons membership
           in each cluster.
           input:
                #X - train data imputed, preprocessed and scaled
                Y - train ages"""

        #X = np.asarray(X)
        #y = np.asarray(y).reshape(-1)

        #self.ClAnalysis = ca.ClusterAnalysis()
        #self.centers_, self.labels_ = self.ClAnalysis.kmeans_clustering(
        #    X, self.n_clusters
        #)

        self.cluster_bio_age_ = self.clusters_biological_age(y, labels)
        return self

        #self.model = KMeans(n_clusters=self.n_clusters)
        #self.labels = self.model.fit_predict(X)
        #self.centers = self.model.cluster_centers_

        #self.compute_cluster_ages(y)

    """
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

    def biol_age(self, cluster_number, bio_age):
        """Method for biological age calculation based on:

        :param test_data_scaled: scaled test dataset
        :param bio_age: biological age of clusters
        :param centers: centers of clusters
        :return: biological age of a person of the cluster
        """


        return bio_age[cluster_number]

    """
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
    def clusters_by_centers(self, X):
        cluster_numbers = []
        for x in X:
            cluster_number = self.cluster_by_center(x, self.centers_)

            cluster_numbers.append(cluster_number)
        return cluster_numbers
    """
    def predict(self, labels):

        # X = np.asarray(X)
        preds = []


        for cluster_number in labels:

            preds.append(
                self.biol_age(cluster_number, self.cluster_bio_age_)
            )

        return np.array(preds)

        # labels = self.model.predict(X)
        # return np.array([self.cluster_ages[l] for l in labels])

    """
    def _evaluate(self, test_data_scaled, test_ages, clusters_bio_age, centers):
        # self.test_ages = self.test_ages.reset_index(drop=True)

        r2, mae, mse, corr, preds = self.evaluate_on_test(
            test_data_scaled,
            test_ages,
            clusters_bio_age,
            centers,
            return_preds=True
        )

        return r2, mae, mse, corr, preds
    """






    """
    def _train_model(self, train_data_scaled, train_ages, clusters_num):
        self.ClAnalysis = ca.ClusterAnalysis()
        self.clustering_interface = ci.ClusteringInterface()

        self.ClAnalysis.elbow(train_data_scaled, range(1, 11))

        centers, labels = \
            self.ClAnalysis.kmeans_clustering(train_data_scaled, clusters_num)

        pca = pca_complex.plot_pca(train_data_scaled, labels, centers, False, None, False)

        clusters_bio_age = self.clusters_biological_age(train_ages, labels)

        return centers, labels, clusters_bio_age
    """



    """
    def compute_cluster_ages(self, train_ages):
        self.cluster_ages = {}
        for c in range(self.n_clusters):
            idx = np.where(self.labels == c)[0]
            self.cluster_ages[c] = np.mean(train_ages[idx])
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
    def __init__(self, k_edges=1):
        """
        k_edges:
            1  — проекция на ближайшее ребро
            >1 — гибрид (медиана)
        """
        self.k_edges = k_edges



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
    def fit(self, tree, cluster_graph, labels, X, ages):

        #comp = labels == labels[patient_idx]
        #print(cluster_graph)
        #for i, j, w in cluster_graph:
        #    print("({0}, {1}): {2}".format(i,j,w))
        self.X = np.asarray(X)
        #self.ages = np.asarray(ages)
        self.ages = ages
        # 1️⃣ MST
        #dist_matrix = cdist(self.X, self.X)
        #mst_sparse = minimum_spanning_tree(dist_matrix)
        self.mst_graph = nx.from_scipy_sparse_array(tree)
        self.cluster_graph = nx.from_scipy_sparse_array(cluster_graph)
        #print(self.mst_graph)
        #print(self.cluster_graph)
        # 2️⃣ якорь (минимальный возраст)
        self.labels = labels
        self.roots = {}

        self.subgraphs = defaultdict(nx.Graph)
        coo = cluster_graph.tocoo()
        edges = list(zip(coo.row, coo.col))
        for edge in edges:
            v1 = edge[0]
            v2 = edge[1]
            edge_cluster = labels[v1]
            self.subgraphs[edge_cluster].add_edge(v1, v2, weight=np.linalg.norm(self.X[v1] - self.X[v2])) #Зробити weight більш універсальним


        subgraphs_keys = self.subgraphs.keys()
        simple_vertexes_clusters = set(labels) - set(subgraphs_keys)

        for cluster in simple_vertexes_clusters:
            vertex_indices = np.where(labels == cluster)[0]
            G_sub=self.subgraphs[cluster]

            if len(vertex_indices) == 1:
                v = int(vertex_indices[0])
                G_sub.add_node(v)
            else:
                raise RuntimeError(
                    f"Cluster {cluster} is marked as simple but has {len(vertex_indices)} vertices"
                )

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

            # 3️⃣ геодезические расстояния
            self.geodesic_clusters[cluster] = nx.single_source_dijkstra_path_length(
                self.subgraphs[cluster], self.roots[cluster], weight="weight"
            )

            # 4️⃣ нормализация геодезики → возраст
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

    def project_point_to_segment(self, x, a, b):
        """
        Проекция точки x на отрезок [a, b]

        returns:
            proj: проекция точки
            t: параметр в [0,1]
            dist: расстояние от x до отрезка
        """
        ab = b - a
        ax = x - a

        denom = np.dot(ab, ab)
        if denom == 0:
            # a == b
            return a, 0.0, np.linalg.norm(x - a)

        t = np.dot(ax, ab) / denom
        t = np.clip(t, 0.0, 1.0)

        proj = a + t * ab
        dist = np.linalg.norm(x - proj)

        return proj, t, dist

    def _nearest_edges(self, x):
        """Поиск ближайших рёбер"""
        edges_and_nodes = []

        for label in list(set(self.labels)):
            edges_nodes = []

            # Перебір ребер серед підграфу
            for i, j in self.subgraphs[label].edges():
                a = self.X[i]   # Перша вершина ребра
                b = self.X[j]   # Друга вершина ребра
                proj, t, dist = self.project_point_to_segment(x, a, b) #Проекція точки x на ab, t та відстань від
                                                                       #проекції до точки x

                edges_and_nodes.append((dist, i, j, t, label))
                edges_nodes.append(i)   #Додати першу вершину ребра до списку вершин ребер
                edges_nodes.append(j)   #Додати другу вершину ребра до списку вершин ребер

            edges_nodes_set = set(edges_nodes)  #Множина вершин ребер підграфа заданого кластера
            all_nodes = set(self.subgraphs[label].nodes())  # Множина всіх вершин підграфа заданого кластера
            single_nodes = all_nodes - edges_nodes_set #Вершини без ребер

            #Перебір одиночних вершин
            for i in list(single_nodes):
                a = self.X[i]
                b = self.X[i]
                proj, t, dist = self.project_point_to_segment(x, a, b) # В даному випадку проекція - точка a, t = 0

                edges_and_nodes.append((dist, i, i, t, label)) #Додавання ребра з одної точки


        edges_and_nodes.sort(key=lambda e: e[0])  #The Python code edges.sort(key=lambda e: e[0]) sorts the list named edges
                                        # in-place, using the first element of each item as the sorting key.
        return edges_and_nodes[:self.k_edges]

    def predict(self, X_test):
        X_test = np.asarray(X_test)
        preds = []

        for x in X_test:
            #geo_candidates = []
            geo_candidates = {}
            for _, i, j, t, label in self._nearest_edges(x):
                g_i = self.geodesic_clusters[label][i]
                edge_len = np.linalg.norm(self.X[j] - self.X[i])
                g_x = g_i + t * edge_len
                geo_candidates[label] = g_x



            # values и keys отдельно
            labels = np.array(list(geo_candidates.keys()))
            values = np.array(list(geo_candidates.values()))

            # 1️⃣ медиана по значениям
            g_final = np.median(values)

            # 2️⃣ индекс значения, ближайшего к медиане
            idx = np.argmin(np.abs(values - g_final))

            # 3️⃣ соответствующий ключ
            label_median = labels[idx]

            preds.append(self._geo_to_age(g_final, label_median))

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


def pipeline_cycle(number_of_high_correlation_features, X_train_with_ages, X_test_with_ages, validation):

    # Example for finding optimal k
    silhouette_scores = []

    for num_clusters in range(2, 30):
        pipeline = Pipeline(steps=[
            ("corr_select", cors.CorrelationSelector(k=number_of_high_correlation_features, method="pearson")),
            ("age_imputer", abi.AgeBinImputer(
                age_col="age",
                # features=features,
                bin_width=5
            )),
            ("age_keeper", ak.AgeKeeper(age_col="age")),
            ("scaler", StandardScaler()),
            ("cluster", ca.KMeansClusterer(n_clusters=num_clusters, random_state=42))
            # ("cluster", KMeans(n_clusters=3, random_state=42))

        ])

        # 1️⃣ обучаем pipeline
        #pipeline.fit(X_train_with_ages)
        pipeline.fit(X_train_with_ages)


        # 2️⃣ transform train (без cluster)
        X_train_transformed = pipeline[:-1].transform(X_train_with_ages)



        #labels = pipeline["cluster"].predict(X_train_transformed)

        clusterer = pipeline.named_steps["cluster"]
        # 3️⃣ labels train

        centers = clusterer.cluster_centers_
        labels = clusterer.labels_

        silhouette_avg = silhouette_score(X_train_transformed, labels)
        silhouette_scores.append(silhouette_avg)

    plt.plot(range(2, 30), silhouette_scores, marker='o')
    plt.title('Silhouette Score vs. Number of Clusters')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.show()

    clusters_number = np.argmax(silhouette_scores) + 2

    pipeline = Pipeline(steps=[
        ("corr_select", cors.CorrelationSelector(k=number_of_high_correlation_features, method="pearson")),
        ("age_imputer", abi.AgeBinImputer(
            age_col="age",
            # features=features,
            bin_width=5
        )),
        ("age_keeper", ak.AgeKeeper(age_col="age")),
        ("scaler", StandardScaler()),
        ("cluster", ca.KMeansClusterer(n_clusters=clusters_number, random_state=42))
        # ("cluster", KMeans(n_clusters=3, random_state=42))
    ])

    # 1️⃣ обучаем pipeline
    # pipeline.fit(X_train_with_ages)
    pipeline.fit(X_train_with_ages)

    # 2️⃣ transform train (без cluster)
    X_train_transformed = pipeline[:-1].transform(X_train_with_ages)

    # labels = pipeline["cluster"].predict(X_train_transformed)

    clusterer = pipeline.named_steps["cluster"]
    # 3️⃣ labels train

    centers = clusterer.cluster_centers_
    labels = clusterer.labels_


    """
        if validation == ds.Validation.simple:
            clusters_number = KMeansCBAEstimator.input_interface()
            KMeansCBAEstimator.n_clusters = clusters_number
        else:
            pass
    """

        # 4️⃣ PCA (ТОЛЬКО для визуализации) #######################################################
    title = f"Train data (PCA, 3D)"
    #pca_visualizer = pc.PCAVisualizer(n_components=3, plot_every_n_folds=1)
    pca_visualizer = tsne.TSNEVisualizer(n_components=3, plot_every_n_folds=1)

    pca_visualizer.fit(X_train_transformed)
    pca_visualizer.plot_pca(X_train_transformed, y=None, title=title, gradient=False)

    pca_visualizer2 = tsne.TSNEVisualizer(n_components=3, plot_every_n_folds=1)
    #pca_visualizer2 = pc.PCAVisualizer(n_components=3, plot_every_n_folds=1)
    pca_visualizer2.fit(X_train_transformed)



    pca_visualizer2.plot_pca(X_train_transformed, y=None, title=title, membership_matrix=labels, gradient=False)


    ##########################################################################################





    KMeansCBAEstimator = KMeansClusterBiologicalAgeEstimator(3)
    #train_age
    age_train = pipeline.named_steps["age_keeper"].get_age()


    X_test_transformed = pipeline[:-1].transform(X_test_with_ages)
    test_labels = clusterer.predict(X_test_transformed)
    #Only after transform X_test_with_ages
    age_test = pipeline.named_steps["age_keeper"].get_age()


    KMeansCBAEstimator.fit(age_train, labels)
    predictions = KMeansCBAEstimator.predict(test_labels)
    r2, mae, mse, corr = KMeansCBAEstimator.evaluate_on_test(predictions, age_test)
    #test_labels_handle = KMeansCBAEstimator.clusters_by_centers(X_test_transformed)


    """
    if len(test_labels) == len(test_labels_handle):
        print("Equals!")
        for i in range(0, len(test_labels), 1):
            if test_labels[i] != test_labels_handle[i]:
                print("Not equals")
                break
    """
    #KMeansCBAEstimator.predict()

    #train_labels = pipeline[-1].predict(X_train_transformed)


    # pca_visualizer.fit_transform(X_train_transformed)
    # pca = PCA(n_components=3)
    # X_pca = pca.fit_transform(X_train_transformed)

    # 5️⃣ 3D plot
    # fig = plt.figure(figsize=(7, 6))
    # ax = fig.add_subplot(111, projection="3d")

    # scatter = ax.scatter(
    #    X_pca[:, 0],
    #    X_pca[:, 1],
    #    X_pca[:, 2],
    #    c=train_labels,
    #    cmap="tab10",
    #    s=15,
    #    alpha=0.8
    # )

    # ax.set_title(f"Fold {fold_idx + 1}: Train data (PCA, 3D)")
    # ax.set_xlabel("PC1")
    # ax.set_ylabel("PC2")
    # ax.set_zlabel("PC3")

    # plt.tight_layout()
    # plt.show()

    # 6️⃣ silhouette на test
    # labels = pipeline.predict(test_df)

    """
    score = silhouette_score(X_test_transformed, test_labels)
    scores.append(score)
    
    print(f"Fold {fold_idx + 1}: silhouette = {score:.4f}")
    """

    return r2, mae, mse, corr, predictions


def pipeline_cycle_cmeans(pipeline, X_train_with_ages, X_test_with_ages, validation):
    # 1️⃣ обучаем pipeline
    pipeline.fit(X_train_with_ages)

    # 2️⃣ transform train (без cluster)
    X_train_transformed = pipeline[:-1].transform(X_train_with_ages)

    # labels = pipeline["cluster"].predict(X_train_transformed)

    clusterer = pipeline.named_steps["cluster"]
    # 3️⃣ labels train

    #centers = clusterer.cluster_centers_
    #u = clusterer.membership_matrix_

    """
    if validation == ds.Validation.simple:
        clusters_number = KMeansCBAEstimator.input_interface()
        KMeansCBAEstimator.n_clusters = clusters_number
    else:
        pass
    """

    # 4️⃣ PCA (ТОЛЬКО для визуализации) #######################################################
    title = f"Train data (PCA, 3D)"
    pca_visualizer = pc.PCAVisualizer(n_components=3, plot_every_n_folds=1)

    pca_visualizer.fit(X_train_transformed)
    pca_visualizer.plot_pca(X_train_transformed, y=None, title=title, gradient=False)

    pca_visualizer2 = pc.PCAVisualizer(n_components=3, plot_every_n_folds=1)
    pca_visualizer2.fit(X_train_transformed)



    pca_visualizer2.plot_pca(X_train_transformed, y=None, title=title, membership_matrix=u,
                                 gradient=False)
    #pca = pca_complex.plot_pca(train_data_scaled, u, centers, False, None, False)

    ##########################################################################################

    CMeansCBAEstimator = CMeansClusterBiologicalAgeEstimator(m=2)

    # train_age
    age_train = pipeline.named_steps["age_keeper"].get_age()

    X_test_transformed = pipeline[:-1].transform(X_test_with_ages)
    # Only after transform X_test_with_ages
    age_test = pipeline.named_steps["age_keeper"].get_age()

    CMeansCBAEstimator.fit(age_train, u=u)
    u_handle = CMeansCBAEstimator.membership_from_distances(X_test_transformed, centers=centers)
    test_labels = clusterer.predict(X_test_transformed)
    test_membership = clusterer.membership_matrix_
    predictions = CMeansCBAEstimator.predict(test_membership)
    r2, mae, mse, corr = CMeansCBAEstimator.evaluate_on_test(predictions, age_test)
    pass


    #KMeansCBAEstimator.fit(age_train, labels)
    #predictions = KMeansCBAEstimator.predict(test_labels)
    #r2, mae, mse, corr = KMeansCBAEstimator.evaluate_on_test(predictions, age_test)
    # test_labels_handle = KMeansCBAEstimator.clusters_by_centers(X_test_transformed)


    """
    if len(test_labels) == len(test_labels_handle):
        print("Equals!")
        for i in range(0, len(test_labels), 1):
            if test_labels[i] != test_labels_handle[i]:
                print("Not equals")
                break
    """
    # KMeansCBAEstimator.predict()

    # train_labels = pipeline[-1].predict(X_train_transformed)

    # pca_visualizer.fit_transform(X_train_transformed)
    # pca = PCA(n_components=3)
    # X_pca = pca.fit_transform(X_train_transformed)

    # 5️⃣ 3D plot
    # fig = plt.figure(figsize=(7, 6))
    # ax = fig.add_subplot(111, projection="3d")

    # scatter = ax.scatter(
    #    X_pca[:, 0],
    #    X_pca[:, 1],
    #    X_pca[:, 2],
    #    c=train_labels,
    #    cmap="tab10",
    #    s=15,
    #    alpha=0.8
    # )

    # ax.set_title(f"Fold {fold_idx + 1}: Train data (PCA, 3D)")
    # ax.set_xlabel("PC1")
    # ax.set_ylabel("PC2")
    # ax.set_zlabel("PC3")

    # plt.tight_layout()
    # plt.show()

    # 6️⃣ silhouette на test
    # labels = pipeline.predict(test_df)

    """
    score = silhouette_score(X_test_transformed, test_labels)
    scores.append(score)

    print(f"Fold {fold_idx + 1}: silhouette = {score:.4f}")
    """

    return r2, mae, mse, corr, predictions

def pipeline_cycle_mst(pipeline, X_train_with_ages, X_test_with_ages, validation, counter):
    # 1️⃣ обучаем pipeline
    #pipeline.fit(X_train_with_ages) #

    # 2️⃣ transform train (без cluster)
    #X_train_transformed = pipeline[:-1].transform(X_train_with_ages)

    # labels = pipeline["cluster"].predict(X_train_transformed)

    #clusterer = pipeline.named_steps["cluster"]

    # Так правильно.
    preprocess = pipeline[:-1]
    clusterer = pipeline[-1]

    preprocess.fit(X_train_with_ages)
    X_train_transformed = preprocess.transform(X_train_with_ages)
    #!!!!
    clusterer.fit(X_train_transformed)
    # 3️⃣ labels train

    #centers = clusterer.cluster_centers_
    #u = clusterer.membership_matrix_

    """
    if validation == ds.Validation.simple:
        clusters_number = KMeansCBAEstimator.input_interface()
        KMeansCBAEstimator.n_clusters = clusters_number
    else:
        pass
    """


    # 4️⃣ PCA (ТОЛЬКО для визуализации) #######################################################
    title = f"Train data (PCA, 3D)"
    #pca_visualizer = pc.PCAVisualizer(n_components=3, plot_every_n_folds=1)
    pca_visualizer = tsne.TSNEVisualizer(n_components=3, plot_every_n_folds=1)

    pca_visualizer.fit(clusterer.model_.X_fit_)
    pca_visualizer.plot_pca(clusterer.model_.X_fit_, title=title)

    pca_visualizer2 = tsne.TSNEVisualizer(n_components=3, plot_every_n_folds=1)
    pca_visualizer2.fit(clusterer.model_.X_fit_)

    pca_visualizer2.plot_mst_pca(clusterer.model_)
    # pca = pca_complex.plot_pca(train_data_scaled, u, centers, False, None, False)

    ##########################################################################################

    #!!!
    MSTCBAEstimator = MSTClusterBiologicalAgeEstimator(k_edges=1)

    # train_age
    age_train = pipeline.named_steps["age_keeper"].get_age()

    X_test_transformed = pipeline[:-1].transform(X_test_with_ages)
    # Only after transform X_test_with_ages
    age_test = pipeline.named_steps["age_keeper"].get_age()



    #!!!
    MSTCBAEstimator.fit(clusterer.tree, clusterer.cluster_graph, clusterer.labels_, X_train_transformed, age_train)
    #!!!
    predictions = MSTCBAEstimator.predict(X_test_transformed)
    #!!!
    r2, mae, mse, corr = MSTCBAEstimator.evaluate_on_test(predictions, age_test)


    pass

    # KMeansCBAEstimator.fit(age_train, labels)
    # predictions = KMeansCBAEstimator.predict(test_labels)
    # r2, mae, mse, corr = KMeansCBAEstimator.evaluate_on_test(predictions, age_test)
    # test_labels_handle = KMeansCBAEstimator.clusters_by_centers(X_test_transformed)

    """
    if len(test_labels) == len(test_labels_handle):
        print("Equals!")
        for i in range(0, len(test_labels), 1):
            if test_labels[i] != test_labels_handle[i]:
                print("Not equals")
                break
    """
    # KMeansCBAEstimator.predict()

    # train_labels = pipeline[-1].predict(X_train_transformed)

    # pca_visualizer.fit_transform(X_train_transformed)
    # pca = PCA(n_components=3)
    # X_pca = pca.fit_transform(X_train_transformed)

    # 5️⃣ 3D plot
    # fig = plt.figure(figsize=(7, 6))
    # ax = fig.add_subplot(111, projection="3d")

    # scatter = ax.scatter(
    #    X_pca[:, 0],
    #    X_pca[:, 1],
    #    X_pca[:, 2],
    #    c=train_labels,
    #    cmap="tab10",
    #    s=15,
    #    alpha=0.8
    # )

    # ax.set_title(f"Fold {fold_idx + 1}: Train data (PCA, 3D)")
    # ax.set_xlabel("PC1")
    # ax.set_ylabel("PC2")
    # ax.set_zlabel("PC3")

    # plt.tight_layout()
    # plt.show()

    # 6️⃣ silhouette на test
    # labels = pipeline.predict(test_df)

    """
    score = silhouette_score(X_test_transformed, test_labels)
    scores.append(score)

    print(f"Fold {fold_idx + 1}: silhouette = {score:.4f}")
    """

    #!!!
    return r2, mae, mse, corr, predictions


if __name__ == '__main__':

    provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age = cs.case_3()
    """
    import matplotlib.pyplot as plt

    x = [4, 5, 10, 4, 3, 11, 14 , 6, 10, 12]
    y = [21, 19, 24, 17, 16, 25, 24, 22, 21, 21]

    plt.scatter(x, y)
    plt.show()

    data = list(zip(x, y))
    inertias = []
    
    

    for i in range(1,11):
        kmeans = KMeans(n_clusters=i)
        kmeans.fit(data)
        inertias.append(kmeans.inertia_)

    plt.plot(range(1,11), inertias, marker='o')
    plt.title('Elbow method')
    plt.xlabel('Number of clusters')
    plt.ylabel('Inertia')
    plt.show()
    """


    # Fill empty
    dataframe, method = fe.load_and_drop_dataset(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=2, imputing_method=di.ImputingMethod.mean)
    number_of_high_correlation_features = 5
    #dataframe, method = fe.load_and_drop_dataset(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=8, imputing_method=di.ImputingMethod.mean)
    #fe.create_filled(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=6, imputing_method=di.ImputingMethod.mean)

    valid = ds.Validation.cross_validation
    #splitter = ds.DatasetSplitter(validation=valid)
    #folds = splitter.split(dataframe, RANDOM_STATE=42, bin_left_bound=15, bin_right_bound=95)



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


    cluster_type = ClusteringType.mst


    results = []

    scores = []


    bin_width = 5
    age_min = 15
    age_max = 95

    features = dataframe.columns.tolist()



    pipeline_c_means = Pipeline(steps=[
        ("corr_select", cors.CorrelationSelector(k=number_of_high_correlation_features, method="pearson")),

        ("age_imputer", abi.AgeBinImputer(
            age_col="age",
            #features=features,
            bin_width=5
        )),
        ("age_keeper", ak.AgeKeeper(age_col="age")),
        ("scaler", StandardScaler()),
        ("cluster", ca.CMeansClusterer(n_clusters=3, m=2.0, error = 0.005, maxiter = 1000, random_state=42))

    ])



    pipeline_mst = Pipeline(steps=[
        ("corr_select", cors.CorrelationSelector(k=number_of_high_correlation_features, method="pearson")),

        ("age_imputer", abi.AgeBinImputer(
            age_col="age",
            # features=features,
            bin_width=5
        )),
        ("age_keeper", ak.AgeKeeper(age_col="age")),
        ("scaler", StandardScaler()),
        ("cluster", ca.MSTClusterer(cutoff_scale=0.5, approximate=False))
        # ("cluster", KMeans(n_clusters=3, random_state=42))
    ])



    """
    pipeline.fit(X_train)
    
    clusterer = pipeline.named_steps["cluster"]
    
    labels = clusterer.labels_
    membership = clusterer.membership_matrix_
    centers = clusterer.cluster_centers_
    
    test_labels = clusterer.predict(X_test)
    test_membership = clusterer.membership_matrix_"""

    #pca_visualizer = pc.PCAVisualizer(n_components=3, plot_every_n_folds=1)


    if valid == ds.Validation.simple:
        splitter = ds.StratifiedSplitter()
        X_train, X_test, ages_train, ages_test = splitter.run_simple_split(dataframe, RANDOM_STATE=42, bin_width=bin_width, bin_left_bound=age_min, bin_right_bound=age_max)

        train_X_Y = pd.concat([X_train, ages_train], axis=1)
        test_X_Y = pd.concat([X_test, ages_test], axis=1)

        if cluster_type == ClusteringType.k_means:
            pipeline_cycle(number_of_high_correlation_features, train_X_Y, test_X_Y, valid)
        elif cluster_type == ClusteringType.c_means:
            pipeline_cycle_cmeans(pipeline_c_means, train_X_Y, test_X_Y, valid)
        elif cluster_type == ClusteringType.mst:
            pipeline_cycle_mst(pipeline_mst, train_X_Y, test_X_Y, valid)


    elif valid == ds.Validation.cross_validation:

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

        counter = 0

        for fold_idx, (train_idx, test_idx) in enumerate(
                cv.split(dataframe, y=dataframe["age"])
        ):
            X_train_with_ages = dataframe.iloc[train_idx]
            X_test_with_ages = dataframe.iloc[test_idx]

            if cluster_type == ClusteringType.k_means:
                r2, mae, mse, corr, preds =  pipeline_cycle(number_of_high_correlation_features, X_train_with_ages, X_test_with_ages, valid)
            elif cluster_type == ClusteringType.c_means:
                r2, mae, mse, corr, preds =  pipeline_cycle_cmeans(pipeline_c_means, X_train_with_ages, X_test_with_ages, valid)
            elif cluster_type == ClusteringType.mst:
                #!!!
                r2, mae, mse, corr, preds = pipeline_cycle_mst(pipeline_mst, X_train_with_ages, X_test_with_ages,
                #!!!
                valid, counter)
                pass
                #pipeline_cycle_mst(pipeline_mst, X_train_with_ages, X_test_with_ages,
                #                                                  valid, counter)
            counter+=1
            # 4. оценка

            #!!!
            preds = np.array(preds)



            #!!!
            maes.append(mae)

            # corr = np.corrcoef(preds, y_test)[0, 1]
            #!!!
            correlations.append(corr)

            # r2 = r2_score(y_test, preds)
            #!!!
            r2_scores_list.append(r2)

        print("MAE по фолдам:", maes)
        print("Середній MAE:", np.mean(maes))
        print("Середня кореляція:", np.mean(correlations))
        print("Середній R2:", np.mean(r2_scores_list))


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

