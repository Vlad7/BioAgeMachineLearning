import cluster_analysis as ca
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans
from sklearn.preprocessing import StandardScaler    #Standardize features by removing the mean and scaling to unit variance.

#import webcolors as wc
import skfuzzy as fuzz
from sklearn.model_selection import train_test_split

from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.distance import cdist
import clustering_interfaces as ci
import features
import features as ft
import sys
from enum import Enum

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


from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
import features as gf
import cases as cs
import pre_processed_dataset_loader as ppdl
import clustering_interfaces as ci
import enum as e
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedKFold

class ClusteringType(e.Enum):
    k_means = 1
    c_means = 2

class Validation(e.Enum):
    simple = 1
    cross_validation = 2

class ClusterBiologicalAgeEstimator:

    def __init__ (self, dataframe, clustering_type, validation):
        self.dataframe = dataframe
        self.clustering_type = clustering_type
        self.validation = validation

        if validation == Validation.simple:
            self.run_simple_validation()

        elif validation == Validation.cross_validation:
            self.run_cross_validation()
            return  # important

        self._prepare_validation_split()
        """
        # 1. Валидация
        

        # 2. Масштабирование
        self._scale_data()

        # 3. Обучение выбранной кластеризацией
        self._train_clustering_model()

        # 4. Оценка на тесте
        self._evaluate()
        if validation == Validation.simple:
            # Split dataset on train and test datasets with ages accordingly
            self.train_data, self.test_data, self.train_ages, self.test_ages = (
                self.split_on_train_and_test_datasets(dataframe, age_bins=True))
        elif validation == Validation.cross_validation:
            self.cross_validate_cluster_model()
        # Print train data with selected features
        print("Training data:")
        print(self.train_data)

        # Train ages
        print("Training ages:")
        print(self.train_ages)

        #ages = dataframe['age']  # Сохраняем колонку в отдельную переменную
        #df_no_age = dataframe.drop(columns=['age'])  # Убираем Age из датафрейма

        #std_scaler = StandardScaler()
        #scaled = std_scaler.fit_transform(df_no_age)

        # Biomarkers scaled
        std_scaler = StandardScaler()

        # Лучше использовать один и тот же Scaler
        self.train_data_scaled = std_scaler.fit_transform(self.train_data.values)
        self.test_data_scaled = std_scaler.fit_transform(self.test_data.values)

        pc.plot_pca(self.train_data_scaled)

        self.ClAnalysis = ca.ClusterAnalysis()

        clustering_interface = ci.ClusteringInterface()

        if clustering_type == ClusteringType.k_means:

            self.ClAnalysis.elbow(self.train_data_scaled, range(1,11,1))

            clusters_num = clustering_interface.kmeans_clustering_input()
            centers, labels = self.ClAnalysis.kmeans_clustering(self.train_data_scaled, clusters_num) # Кластеризація на даних тренувальної вибірки

            pc.plot_pca(self.train_data_scaled, labels, centers,show_indexes=False,ages=None, gradient=False)

            clusters_bio_age_dict = self.biological_age_of_clusters(centers, labels)

            self.test_ages = self.test_ages.reset_index(drop=True)

            MAE = self.evaluate_on_test_kmeans(self.test_data_scaled, self.test_ages, clusters_bio_age_dict, centers)

            print(MAE)

        elif clustering_type == ClusteringType.c_means:
            clusters_num = clustering_interface.cmeans_clustering_input()
            centers, u = self.ClAnalysis.cmeans_clustering(self.train_data_scaled,
                                                                clusters_num)  # Кластеризація на даних тренувальної вибірки
            pc.plot_pca(self.train_data_scaled, u, centers,show_indexes=False,ages=None, gradient=False)


            clusters_bio_age_dict = self.clusters_bio_age_c_means_handmade(self.train_ages, u)
            clusters_bio_age_dict_AI = self.clusters_bio_age_c_means(self.train_ages, u)

            print(clusters_bio_age_dict_AI)
            clusters_bio_age = [clusters_bio_age_dict_AI[key] for key in sorted(clusters_bio_age_dict_AI.keys())]
       
                    centers: numpy array shape (C, n_features) - центры кластеров в признаковом пространстве
           
            centers = np.asarray(centers)  # (C, F)


            self.test_ages = self.test_ages.reset_index(drop=True)

            MAE = self.evaluate_on_test(self.test_data_scaled, self.test_ages, clusters_bio_age, centers, 3, False)
           
            print(MAE)
            MAE = 0
            for index in range(len(self.test_data_scaled)):
                age = self.biol_age(self.test_data_scaled[index], clusters_bio_age_dict, centers)
                age_target = self.test_ages[index]
                MAE += abs(age - age_target)
                print(age)

            MAE = MAE / len(self.test_data_scaled)
            #print(MAE)
        #for index, row in self.test_data_scaled.iterrows():
        #    age = self.biol_age(row, bio_age, centers)
        #    print(age)
        # ClAnalysisBiochemistryBoth.cmeans_factory()
        # ClAnalysisMale.minimal_spanning_tree_clustering()

        # train_ages_scaled = std_scaler.fit_transform(self.train_ages.values)
        # test_ages_scaled = std_scaler.fit_transform(self.test_ages.values)
        # self.train_data_sfs_scaled, self.test_data_sfs_scaled, self.train_ages_scaled, self.test_ages_scaled = (
        #    self.scale(self.train_data, self.test_data, self.train_ages, self.test_ages))

        # print(len(self.train_data_selected_features))
        """

    """
    def scale(self, data):
        # Scaling

        std_scaler = StandardScaler()
        #elf.train_data_selected_features_set_scaled = std_scaler.fit_transform(
        #    self.train_data_selected_features.values)
        scaled = std_scaler.fit_transform(data)
        return scaled
    """
    def _scale_data(self):
        self.scaler = StandardScaler()
        self.train_data_scaled = self.scaler.fit_transform(self.train_data.values)
        self.test_data_scaled = self.scaler.transform(self.test_data.values)

    """
    def _train_clustering_model(self):

        if self.clustering_type == ClusteringType.k_means:
            self._train_kmeans()

        elif self.clustering_type == ClusteringType.c_means:
            self._train_cmeans()
    """
    def _train_clustering_model(self, C):

        if self.clustering_type == ClusteringType.k_means:
            self._train_kmeans(C)
            pca = pca_complex.plot_pca(self.train_data_scaled, self.labels, self.centers, False, None, False)


        elif self.clustering_type == ClusteringType.c_means:
            self._train_cmeans(C, m=2)
            pca = pca_complex.plot_pca(self.train_data_scaled, self.u, self.centers, False, None, False)


    def move_age_bin_column_to_after_age_position(self, data):
        """Move age bin column from the end to position after age

        :param data: data - dataframe
        :return: data - datafreme with moved column
        """
        # Впевнимося, що Age_bin переміщається одразу після Age
        columns = list(data.columns)
        age_index = columns.index("age") #Отримуємо індекс колонки "age"
        columns.remove("AgeBin")  # Прибираємо Age_bin з поточної позиції
        columns.insert(age_index + 1, "AgeBin")  # Вставляемо Age_bin одразу після Age

        # Переставляємо колонки
        data = data[columns]

        return data


    ############################## SPLIT ON TRAIN AND TEST DATASETS #######################
    def age_stratified_split(df, age_column, test_size=0.2, bin_width=5, random_state=42):
        """
        Делает идеальное стратифицированное разбиение по возрасту. AI

        - Создает бины возраста шириной bin_width
        - Объединяет малые бины (<=1 объект) с соседними
        - Делает stratify-разбиение без потери данных
        """

        # 1. Создаем возрастные бины
        min_age = df[age_column].min()
        max_age = df[age_column].max()

        bins = np.arange(min_age, max_age + bin_width, bin_width)
        df = df.copy()
        df["__AgeBin"] = pd.cut(df[age_column], bins=bins, include_lowest=True)

        # 2. Объединяем слишком маленькие бины
        bin_counts = df["__AgeBin"].value_counts().sort_index()

        for bin_interval, count in bin_counts.items():
            if count <= 1:
                # Найдём соседний бин (предыдущий или следующий)
                idx = list(bin_counts.index).index(bin_interval)

                if idx == 0:
                    # объединяем со следующим
                    target_bin = bin_counts.index[idx + 1]
                else:
                    # объединяем с предыдущим
                    target_bin = bin_counts.index[idx - 1]

                df.loc[df["__AgeBin"] == bin_interval, "__AgeBin"] = target_bin

        # 3. Теперь делаем stratify-разбиение
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df["__AgeBin"],
            random_state=random_state
        )

        # Убираем служебный столбец
        train_df = train_df.drop(columns=["__AgeBin"])
        test_df = test_df.drop(columns=["__AgeBin"])

        return train_df, test_df

    def _prepare_validation_split(self):
        if self.validation == Validation.simple:
            self.train_data, self.test_data, self.train_ages, self.test_ages = \
                self.split_on_train_and_test_datasets(self.dataframe, age_bins=True)

        elif self.validation == Validation.cross_validation:
            self.cross_validate_cluster_model()
            # cross-validation не требует тренировки на одном сплите
            # Можно остановить выполнение здесь
            return
    ###################################################################################################################
    ####################################################### VALIDATION ################################################
    ###################################################################################################################
    def run_simple_validation(self):
        # 1. train/test split
        (self.train_data,
         self.test_data,
         self.train_ages,
         self.test_ages) = self.split_on_train_and_test_datasets(
            self.dataframe, age_bins=True
        )

        # 2. scaling
        scaler = StandardScaler()
        self.train_data_scaled = scaler.fit_transform(self.train_data)
        self.test_data_scaled = scaler.transform(self.test_data)

        pca = pca_complex.plot_pca(self.train_data_scaled, None)
        # 3. кластеризация и предсказания
        self._train_clustering_model()  #self.train_data_scaled)


        # 4. оценка
        self._evaluate()

        #self._evaluate(self.test_data_scaled, self.test_ages, self.clusters_bio_age, self.centers)

        #def evaluate_on_test_kmeans(self, test_X, test_ages, cluster_ages, centers, return_preds=False):

    # def evaluate_on_test_kmeans(self, test_X, test_ages, cluster_ages, centers, return_preds=False):
    def run_cross_validation(self, folds=5):
        df = self.dataframe
        X = df.drop(columns=["age"]).values
        ages = df["age"].values

        results = self.cross_validate_cluster_model(X, ages, folds=folds)

        print(results)

    def stratified_kfold_age(self, X, y, folds=5):

        #bins = np.linspace(y.min(), y.max(), 10)
        #y_bins = np.digitize(y, bins)
        # 1. Генеруємо вікові бiни (квантілі)
        y_bins = pd.qcut(y, q=10, duplicates='drop', labels=False)

        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

        for train_indexes, test_indexes in skf.split(X, y_bins):
            # for train_idx, test_idx in kf.split(X):
            yield train_indexes, test_indexes

    def cross_validate_cluster_model(self, X, ages, C=50, m=2.0, folds=5):
        kf = KFold(n_splits=folds, shuffle=True, random_state=42)

        #bins = np.linspace(ages.min(), ages.max(), 10)
        #y_bins = np.digitize(ages, bins)

        maes = []
        correlations = []
        r2_scores_list = []

        for train_idx, test_idx in self.stratified_kfold_age(X, ages, folds=5):
            self.train_data, self.test_data = X[train_idx], X[test_idx]
            self.train_ages, self.test_ages = ages[train_idx], ages[test_idx]



            # 2. scaling
            scaler = StandardScaler()
            self.train_data_scaled = scaler.fit_transform(self.train_data)
            self.test_data_scaled = scaler.transform(self.test_data)

            pca = pca_complex.plot_pca(self.train_data_scaled, None)
            # 3. кластеризация и предсказания
            self._train_clustering_model(C)  # self.train_data_scaled)

            # 4. оценка
            r2, mae, mse, corr, preds = self._evaluate()

            preds = np.array(preds)

            #X_train, X_test = X[train_idx], X[test_idx]
            #y_train, y_test = ages[train_idx], ages[test_idx]

            # --- 1. Тренуємо кластеризацію ---
            #centers, u = fuzzy_c_means_fit(X_train, C=C, m=m)

            # --- 2. Обчислюємо біологічний вік кожного кластера ---
            #cluster_ages = clusters_bio_age_c_means(y_train, u, m=m)

            # --- 3. Прогнозуємо вік на тесті ---
           #preds = []
            #for x in X_test:
            #    preds.append(predict_age_for_sample(x, cluster_ages, centers, m=m))
            #preds = np.array(preds)

            # --- 4. Метрики ---
            #mae = np.mean(np.abs(preds - y_test))
            maes.append(mae)

            #corr = np.corrcoef(preds, y_test)[0, 1]
            correlations.append(corr)

            #r2 = r2_score(y_test, preds)
            r2_scores_list.append(r2)

        print("MAE по фолдам:", maes)
        print("Середній MAE:", np.mean(maes))
        print("Середня кореляція:", np.mean(correlations))
        print("Середній R2:", np.mean(r2_scores_list))

    def split_on_train_and_test_datasets_based_on_age_bins(self, data, test_size=0.2, bin_width=10, random_state=42):
        """Делает идеальное стратифицированное разбиение по возрасту.

        - Создает бины возраста шириной bin_width
        - Объединяет малые бины (<=1 объект) с соседними
        - Делает stratify-разбиение без потери данных

            Розділити вибірку на тренувальну та тестову на основі вікових бінів.
            Вікові біни - це як би вікові групи
        :param data: input data
        :return: train_data, test_data - dataframes
        """


        # Порожні dataфрейми для тренувальної та тестової вибірок (як для даних), так і для віків.
        train_data = pd.DataFrame()
        test_data = pd.DataFrame()

        train_ages = pd.DataFrame()
        test_ages = pd.DataFrame()

        # 1. Создаем возрастные бины
        min_age = data['age'].min()
        max_age = data['age'].max()

        bins = np.arange(min_age, max_age + bin_width, bin_width)
        df = data.copy()

        labels = [f"{bins[i]}-{bins[i + 1]}" for i in range(len(bins) - 1)]

        df["AgeBin"] = pd.cut(data['age'], bins=bins, labels=labels, include_lowest=True)
        # Розбиваємо на вікові біни
        #bins = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        #labels = ['10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90']
        #data['AgeBin'] = pd.cut(data['age'], bins=bins, labels=labels, include_lowest=True)
        #data['AgeBin'] = pd.cut(data['age'], bins=bins, labels=labels)
        # 2. Объединяем слишком маленькие бины
        bin_counts = df["AgeBin"].value_counts().sort_index()
        # Move AgeBin column after age column
        df = self.move_age_bin_column_to_after_age_position(df)

        for bin_interval, count in bin_counts.items():
            if count <= 1:
                # Найдём соседний бин (предыдущий или следующий)
                idx = list(bin_counts.index).index(bin_interval)

                if idx == 0:
                    # объединяем со следующим
                    target_bin = bin_counts.index[idx + 1]
                else:
                    # объединяем с предыдущим
                    target_bin = bin_counts.index[idx - 1]

                df.loc[df["__AgeBin"] == bin_interval, "__AgeBin"] = target_bin

        # 3. Теперь делаем stratify-разбиение
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df["AgeBin"],
            random_state=random_state
        )


        # Xtrain - тренувальна вибірка, вхідні дані (біомаркери) без віку та вікового біну
        Xtrain = train_df.drop(columns=['age', 'AgeBin'], axis=1)
        # Xtest - тестова вибірка без віку та вікового біну
        Xtest = test_df.drop(columns=['age', 'AgeBin'], axis=1)

        # ytrain - тренувальна вибірка, цільова змінна - вік
        ytrain = train_df['age']

        # ytest - тестова вибірка, цільова змінна - вік
        ytest = test_df['age']

        return Xtrain, Xtest, ytrain, ytest









    def split_on_train_and_test_datasets_based_on_age_bins_loss_bins(self, data):
        """
            Розділити вибірку на тренувальну та тестову на основі вікових бінів.
            Вікові біни - це як би вікові групи
        :param data: input data
        :return: train_data, test_data - dataframes
        """

        # Порожні dataфрейми для тренувальної та тестової вибірок (як для даних), так і для віків.
        train_data = pd.DataFrame()
        test_data = pd.DataFrame()

        train_ages = pd.DataFrame()
        test_ages = pd.DataFrame()





        # Розбиваємо на вікові біни
        bins = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        labels = ['10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90']
        data['AgeBin'] = pd.cut(data['age'], bins=bins, labels=labels, include_lowest=False)
        # data['AgeBin'] = pd.cut(data['age'], bins=bins, labels=labels)
        # 2. Объединяем слишком маленькие бины

        # Move AgeBin column after age column



        # Пропорциональное разбиение для каждого бина
        for bin_label in labels:

            # data['AgeBin'] == bin_label - це логічний вираз, який перевіряє, чи
            # рівні значення в стовпці ‘AgeBin’ значенню змінної bin_label.  В
            # результаті вийде Series (стовпець) із булевих значень (True або False).

            bin_data = data[data['AgeBin'] == bin_label]  # data[data['AgeBin'] == bin_label]
            # - використовується для фільтрації строк в DataFrame data.
            # Строки, #для яких значення в стовпці ‘AgeBin’ співпадає з
            # bin_label, будуть #обрані.

            # Пропорційний розмір тестового набору залежить від кількості даних у біні
            if len(bin_data) > 1:  # Перевіряємо, що є більше одного елементу для розділу в біні

                # Необхідно перевірити, чи є помилки в даній моделі test_size !!!
                # test_size = min(0.3, 1 / len(bin_data))  # Чем меньше данных, тем меньший тестовый набор до определенного
                # предела 3 обьекта в бине, потом, при большем количестве данных будет меньше тестовый набор

                # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!errors?
                test_size = min(0.3,
                                1 / len(bin_data))  ## Розмір тестової вибірки 10%
                # test_size = 0.1 Чем меньше данных, тем меньший тестовый набор до определенного
                # предела 3 обьекта в бине, потом, при большем количестве данных будет меньше тестовый набор

                # Виведення на екран розміру тестової вибірки
                print("Test size in age bin " + str(test_size))

                # Розбиття вибірки на тренувальні та тестові біни
                # Можливо зробити з y. Можливо зробити стратифікацію
                train_bin, test_bin = train_test_split(bin_data, test_size=test_size, random_state=42)

                # Датафрейм train_data отримується шляхом злиття тренувальних
                # даних з декількох бінів попередніх ітерацій з тренувальними
                # даними для поточного біну по вертикалі (додаються рядки)
                train_data = pd.concat([train_data, train_bin], axis=0)

                # Датафрейм test_data отримується шляхом злиття тестових
                # даних з декількох бінів попередніх ітерацій з тестовими
                # даними для поточного біну по вертикалі (додаються рядки)
                test_data = pd.concat([test_data, test_bin], axis=0)

        # Xtrain - тренувальна вибірка, вхідні дані (біомаркери) без віку та вікового біну
        Xtrain = train_data.drop(['age', 'AgeBin'], axis=1)
        # Xtest - тестова вибірка без віку та вікового біну
        Xtest = test_data.drop(['age', 'AgeBin'], axis=1)

        # ytrain - тренувальна вибірка, цільова змінна - вік
        ytrain = train_data['age']

        # ytest - тестова вибірка, цільова змінна - вік
        ytest = test_data['age']

        return Xtrain, Xtest, ytrain, ytest


    def split_on_train_and_test_datasets_without_bins(self, data):

        # Пустые data'ы для тренировочной и тестовой выборки
        train_data = pd.data()
        test_data = pd.data()

        train_ages = pd.data()
        test_ages = pd.data()

        # Вхідні дані (біомаркери)
        X = data.drop('age', axis=1)

        # Цільова змінна (вік)
        y = data['age']

        # Розбиваємо вибірку на навчальний та тестовий набори
        # test_size=0.1 означає, що 10% даних піде у тестовий набір
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

        # Перевірка розмірів вибірок
        print(f'Розмір навчального набору: {X_train.shape}')
        print(f'Розмір тестового набору: {X_test.shape}')

        train_data = pd.concat([train_data, X_train], axis=0)
        test_data = pd.concat([test_data, X_test], axis=0)

        train_ages = pd.concat([train_ages, y_train], axis=0)
        test_ages = pd.concat([test_ages, y_test], axis=0)
        ##############################!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        ########## Зробити повернення вікових даних

        return train_data, test_data, train_ages, test_ages

    def split_on_train_and_test_datasets(self, data, age_bins=True):
        """  Split dataset on train and test datasets
             input:
                data - dataset
                age_bins - if there is age bins
        """
        # Пустые data'ы для тренировочной и тестовой выборки
        train_data = pd.DataFrame()
        test_data = pd.DataFrame()

        train_ages = pd.DataFrame()
        test_ages = pd.DataFrame()

        if age_bins:
            train_data, test_data, train_ages, test_ages = self.split_on_train_and_test_datasets_based_on_age_bins(data)

        else:
            train_data, test_data, train_ages, test_ages = self.split_on_train_and_test_datasets_without_bins(data)

        # Сбрасываем индексыб, не нужно!!!
        # train_data = train_data.reset_index(drop=True)
        # test_data = test_data.reset_index(drop=True)

        train_data = train_data.sort_index()
        test_data = test_data.sort_index()

        train_ages = train_ages.sort_index()
        test_ages = test_ages.sort_index()

        print("Training data:")
        print(train_data)
        print("\nTest data:")
        print(test_data)

        return train_data, test_data, train_ages, test_ages

        # print(self.data['AgeBin'])

        # X_train, X_test, y_train, y_test = train_test_split(self.train_data_selected_features, self.train_ages.iloc[:,0],
        #                                                    test_size=0.2, random_state=42, stratify=self.train_ages.iloc[:,0])
        # print(X_train)

        ###################################################################
        ###################################################################
        ###################################################################

    def plot_pca_cumulative(self):
        # Principal component analisys for 3 components

        pca = PCA(n_components=len(features))
        principalComponents = pca.fit_transform(scaled_df)
        explained = pca.explained_variance_ratio_

        exp_var_pca = pca.explained_variance_ratio_
        #
        # Cumulative sum of eigenvalues; This will be used to create step plot
        # for visualizing the variance explained by each principal component.
        #
        cum_sum_eigenvalues = np.cumsum(exp_var_pca)

        plt.bar(range(1, len(exp_var_pca) + 1), exp_var_pca, alpha=0.5, align='center',
                label='Індивідуальна пояснена дисперсія')
        plt.step(range(1, len(cum_sum_eigenvalues) + 1), cum_sum_eigenvalues, where='mid',
                 label='Кумулятивна пояснена дисперсія')
        plt.ylabel('Частка поясненої дисперсії')
        plt.xlabel('Індекс головної компоненти')
        plt.legend(loc='best')
        plt.tight_layout()
        plt.grid()
        plt.show()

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


    #################################################################################################
    ############################## K-means biological age detection #################################
    #################################################################################################



    def _train_kmeans(self, C):
        self.ClAnalysis = ca.ClusterAnalysis()
        self.clustering_interface = ci.ClusteringInterface()

        self.ClAnalysis.elbow(self.train_data_scaled, range(1, 11))
        if C == None:
            clusters_num = self.clustering_interface.kmeans_clustering_input()
        else:
            clusters_num = C

        self.centers, self.labels = \
            self.ClAnalysis.kmeans_clustering(self.train_data_scaled, clusters_num)

        self.clusters_bio_age = self.biological_age_of_clusters(self.centers, self.labels)

    def biological_age_of_clusters(self, centers, labels):

        indexes = self.indexes_of_persons_of_each_cluster(labels)
        print(indexes)
        clusters_bio_age = self.biological_age_of_each_cluster(self.train_ages, indexes)
        print(clusters_bio_age)

        return clusters_bio_age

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

    def biological_age_of_each_cluster(self, ages_train_dataframe, indexes_of_persons_in_each_cluster):

        """ Mean ariphmetic biological age for each cluster

            input:
                ages_train_dataframe - dataframe only with ages from train set
                indexes_of_persons_in_each_cluster - dictionary with indexes of
                                                        persons in each claster

            output:
                dictionary with biological age of each cluster
                """

        dictionary_of_biological_age_for_each_cluster = {}

        for cluster_number in indexes_of_persons_in_each_cluster.keys():

            summ = 0

            persons_indexes_in_cluster = indexes_of_persons_in_each_cluster[cluster_number]

            for person_index in persons_indexes_in_cluster:
                # summ += ages_train_dataframe['Age'].values[person_index]
                summ += ages_train_dataframe.values[person_index]

            summ = summ / len(persons_indexes_in_cluster)

            dictionary_of_biological_age_for_each_cluster[cluster_number] = summ

        return dictionary_of_biological_age_for_each_cluster


    def biol_age(self, pacient, bio_age, centers):
        """Method for biological age calculation based on:

        :param test_data_scaled: scaled test dataset
        :param bio_age: biological age of clusters
        :param centers: centers of clusters
        :return: biological age of a person of the cluster
        """

        min_distance = 100000000
        min_index = 0
        for index, center in enumerate(centers):
            dist = distance.euclidean(center, pacient)
            if dist < min_distance:
                min_distance = dist
                min_index = index

        return bio_age[min_index]


    def evaluate_on_test_kmeans(self, test_X, test_ages, cluster_ages, centers, return_preds=False):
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

        test_X = np.asarray(test_X)
        test_ages = np.asarray(test_ages).reshape(-1)
        if test_X.shape[0] != test_ages.shape[0]:
            raise ValueError("test_X and test_ages must have same first dimension")

        preds = []
        for x in test_X:
            preds.append(self.biol_age(x, cluster_ages, centers))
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

        print('Model results:')
        print('R2:', r2)
        print("MAE: {0}; | MAX: {1}; | MIN: {2}".format(mae, max_error, min_error))
        print("MSE: {0}".format(mse))
        print("Correlation: {0}".format(corr))
        #print(f"Time: {execution_time}")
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


    ##########################################################################################
    ############################## C-MEANS BIOLOGICAL AGE ESTIMATION #########################
    ##########################################################################################

    def _train_cmeans(self,C, m=2.0):
        self.ClAnalysis = ca.ClusterAnalysis()
        self.clustering_interface = ci.ClusteringInterface()

        if C == None:
            clusters_num = self.clustering_interface.cmeans_clustering_input()
        else:
            clusters_num = C
        self.centers, self.u = \
            self.ClAnalysis.cmeans_clustering(self.train_data_scaled, clusters_num)

        clusters_bio_age_dict_AI = self.clusters_bio_age_c_means(self.train_ages, self.u,m)
        self.clusters_bio_age = [clusters_bio_age_dict_AI[k] for k in sorted(clusters_bio_age_dict_AI)]

    def clusters_bio_age_c_means_handmade(self, train_ages_dataframe, u):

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

    def clusters_bio_age_c_means(self, train_ages, u, m=2.0):   # Було m=1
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

        x = np.asarray(x).reshape(-1) # Column array
        # расстояния Евклида (L2)
        dists = np.linalg.norm(centers - x, axis=1)  # (C,) Евклидово расстояние между двумя векторами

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

    def predict_age_for_sample(self, x, cluster_ages, centers, m=2.0):
        """
        Для одного примера x: вычислить принадлежности по центрам и вернуть предсказанный возраст.
        cluster_ages: array (C,) - возраст каждого кластера
        """
        u_x = self.membership_from_distances(x, centers, m=m)
        # предсказание — взвешенное среднее cluster_ages по весам u_x
        # сумма u_x = 1, но на всякий случай:
        denom = u_x.sum()
        if denom == 0:
            # защитное поведение
            return np.nan
        return float(np.dot(u_x, cluster_ages) / denom)


    def evaluate_on_test(self, test_X, test_ages, cluster_ages, centers, m=3.0, return_preds=False):
        """
        Посчитать MAE на тестовой выборке.
        test_X: array-like shape (N_test, F)
        test_ages: array-like shape (N_test,)
        cluster_ages: array-like shape (C,)
        Возвращает: MAE (и опционально список предсказаний)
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

        print('Model results:')
        print('R2:', r2)
        print("MAE: {0}; | MAX: {1}; | MIN: {2}".format(mae, max_error, min_error))
        print("MSE: {0}".format(mse))
        print("Correlation: {0}".format(corr))

        #mae = np.mean(np.abs(preds[mask] - test_ages[mask])) Було так
        if return_preds:
            return r2, mae, mse, corr, preds
        return r2, mae, mse, corr


    def _evaluate(self):
        #self.test_ages = self.test_ages.reset_index(drop=True)

        if self.clustering_type == ClusteringType.k_means:
            r2, mae, mse, corr, preds = self.evaluate_on_test_kmeans(
                self.test_data_scaled,
                self.test_ages,
                self.clusters_bio_age,
                self.centers,
                return_preds=True
            )

        elif self.clustering_type == ClusteringType.c_means:
            r2, mae, mse, corr, preds = self.evaluate_on_test(
                self.test_data_scaled,
                self.test_ages,
                self.clusters_bio_age,
                self.centers,
                m=2,
                return_preds=True
            )
        return r2, mae, mse, corr, preds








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




if __name__ == '__main__':

    provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age = cs.case_2()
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
    # fe.create_filled(provider, version, type_, sex, age_lower, age_upper)
    dataframe = ppdl.load_dataset(provider, version, type_, sex, is_hight_correlated_with_age)
    print(dataframe)



    cluster_biological_age_estimator = ClusterBiologicalAgeEstimator(dataframe=dataframe, clustering_type=ClusteringType.c_means, validation=Validation.cross_validation)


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

