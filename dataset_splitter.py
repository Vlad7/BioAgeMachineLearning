import pandas as pd
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split

import numpy as np
import enum as e
import fold as f
class Validation(e.Enum):
    simple = 1
    cross_validation = 2
    both = 3

class DatasetSplitter:

    def __init__(self):
        #self.validation = validation
        pass

    def merge_small_age_bins(self, df, min_count=2):
        """Min_count - minimum persons in Age bin. If less than merge"""
        df = df.copy()

        # обязательно работаем с категориальным типом
        df["AgeBin"] = df["AgeBin"].astype("category")

        while True:
            counts = df["AgeBin"].value_counts().sort_index()  # Age range: count
            small_bins = counts[counts < min_count]  # Small bins age ranges

            if small_bins.empty:
                break

            for bin_ in small_bins.index:
                counts = df["AgeBin"].value_counts().sort_index()
                bins = counts.index.tolist()

                idx = bins.index(bin_)

                left = bins[idx - 1] if idx > 0 else None
                right = bins[idx + 1] if idx < len(bins) - 1 else None

                candidates = []

                if left is not None and counts[left] > 0:
                    candidates.append(left)
                if right is not None and counts[right] > 0:
                    candidates.append(right)

                if not candidates:
                    continue  # защитный случай

                # 🔑 КЛЮЧЕВОЕ ПРАВИЛО: выбираем бин с МЕНЬШИМ count
                target = max(
                    candidates, # See "Merging age bins in splitter" file
                    key=lambda b: (counts[b], -bins.index(b))
                )

                df.loc[df["AgeBin"] == bin_, "AgeBin"] = target

            # 🔥 КРИТИЧНО: удалить исчезнувшие категории
            df["AgeBin"] = df["AgeBin"].cat.remove_unused_categories()


        """
            while True:
                bin_counts = df["AgeBin"].value_counts().sort_index()

                bins = bin_counts.index.tolist()
                small_bins = bin_counts[bin_counts < min_count]

                if small_bins.empty:
                    break  # всё хорошо

                for bin_label in small_bins.index:

                    idx = bins.index(bin_label)

                    # выбираем лучший сосед
                    if idx == 0:
                        target = bins[idx + 1]
                        # small_bins.remove(bin_label)
                    elif idx == len(bins) - 1:
                        target = bins[idx - 1]
                    else:
                        left = bins[idx - 1]
                        right = bins[idx + 1]

                        target = (
                            right
                            if bin_counts[left] >= bin_counts[right]
                            else left
                        )

                    df.loc[df["AgeBin"] == bin_label, "AgeBin"] = target


                    # 🔥 КРИТИЧНО: очищаем категории после каждого шага
                    df["AgeBin"] = df["AgeBin"].cat.remove_unused_categories()
        """"""
        bin_counts = df["AgeBin"].value_counts().sort_index()
        # Move AgeBin column after age column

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

                df.loc[df["AgeBin"] == bin_interval, "AgeBin"] = target_bin
        return df
        """
        return df

class StratifiedSplitter(DatasetSplitter):

    def __init__(self):
        pass

    #######################################################################################
    ############ SPLIT ON TRAIN AND TEST DATASETS BY AGE BINS OR SIMPLE METHOD ############
    #######################################################################################
    def move_age_bin_column_to_after_age_position(self, data):
        """Move age bin column from the end to position after age

        :param data: data - dataframe
        :return: data - datafreme with moved column
        """
        # Впевнимося, що Age_bin переміщається одразу після Age
        columns = list(data.columns)
        age_index = columns.index("age")  # Отримуємо індекс колонки "age"
        columns.remove("AgeBin")  # Прибираємо Age_bin з поточної позиції
        columns.insert(age_index + 1, "AgeBin")  # Вставляемо Age_bin одразу після Age

        # Переставляємо колонки
        data = data[columns]

        return data

    def age_stratified_split(df, age_column, test_size=0.2, bin_width=5, random_state=42):
        """
        Делает идеальное стратифицированное разбиение по возрасту. AI Неправильно !!! Data leackege у перших двох рядках і дублюється merge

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

    def split_on_train_and_test_datasets_based_on_age_bins(self, data, test_size=0.2, bin_width=10, random_state=42, bin_left_bound=15, bin_right_bound=95):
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
        # Не можна, щоб не було витоку даних
        #min_age = data['age'].min()
        #max_age = data['age'].max()

        bins = np.arange(bin_left_bound, bin_right_bound + bin_width, bin_width)
        df = data.copy()

        labels = [f"{bins[i]}-{bins[i + 1]}" for i in range(len(bins) - 1)]

        df["AgeBin"] = pd.cut(data['age'], bins=bins, labels=labels, include_lowest=True, right=False)
        # Розбиваємо на вікові біни
        # bins = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        # labels = ['10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90']
        # data['AgeBin'] = pd.cut(data['age'], bins=bins, labels=labels, include_lowest=True)
        # data['AgeBin'] = pd.cut(data['age'], bins=bins, labels=labels)
        # 2. Объединяем слишком маленькие бины

        df = self.move_age_bin_column_to_after_age_position(df)

        """
        bins = [
            "15-20", "20-25", "25-30", "30-35", "35-40",
            "40-45", "45-50", "50-55", "55-60",
            "60-65", "65-70", "70-75", "75-80",
            "80-85", "85-90", "90-95"
        ]

        # 2️⃣ Задаем нужные количества
        counts = {
            "15-20": 0,
            "20-25": 1,
            "25-30": 7,
            "30-35": 20,
            "35-40": 0,
            "40-45": 1,
            "45-50": 8,
            "50-55": 9,
            "55-60": 0,
            "60-65": 0,
            "65-70": 1,
            "70-75": 5,
            "75-80": 10,
            "80-85": 0,
            "85-90": 0,
            "90-95": 1,
        }

        # 3️⃣ Создаем столбец AgeBin
        age_bins = []
        for bin_name, cnt in counts.items():
            age_bins.extend([bin_name] * cnt)

        df = pd.DataFrame({
            "AgeBin": pd.Categorical(age_bins, categories=bins, ordered=True)})
        """

        df = self.merge_small_age_bins(df, min_count=2)



        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df["AgeBin"],
            random_state=random_state
        )
        # 3. Теперь делаем stratify-разбиение

        """
        train_idx, test_idx = train_test_split(
            df.index,
            test_size=test_size,
            stratify=df["AgeBin"],
            random_state=random_state
        )
        """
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

    def split_on_train_and_test_datasets(self, data, RANDOM_STATE, bin_width=5, bin_left_bound=15, bin_right_bound=95, age_bins=True):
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
            train_data, test_data, train_ages, test_ages = self.split_on_train_and_test_datasets_based_on_age_bins(data, test_size=0.2, random_state=RANDOM_STATE, bin_width=bin_width, bin_left_bound=bin_left_bound, bin_right_bound=bin_right_bound)

        else:
            train_data, test_data, train_ages, test_ages = self.split_on_train_and_test_datasets_without_bins(data)

        # Сбрасываем индексыб, не нужно!!!
        # train_data = train_data.reset_index(drop=True)
        # test_data = test_data.reset_index(drop=True)

        train_data = train_data.sort_index()
        test_data = test_data.sort_index()

        train_ages = train_ages.sort_index()
        test_ages = test_ages.sort_index()

        train_data.reset_index(drop=True, inplace=True)
        test_data.reset_index(drop=True, inplace=True)
        train_ages.reset_index(drop=True, inplace=True)
        test_ages.reset_index(drop=True, inplace=True)

        print("Training data:")
        print(train_data)
        print("\nTest data:")
        print(test_data)

        return train_data, test_data, train_ages, test_ages

        # print(self.data['AgeBin'])

        # X_train, X_test, y_train, y_test = train_test_split(self.train_data_selected_features, self.train_ages.iloc[:,0],
        #                                                    test_size=0.2, random_state=42, stratify=self.train_ages.iloc[:,0])
        # print(X_train)

        ###################################################################################################################
        ####################################################### VALIDATION ################################################
        ###################################################################################################################

    """
    def split_by_validation(self, dataframe, RANDOM_STATE, bin_width = 5, bin_left_bound=15, bin_right_bound=95):
        """#Select validation split type#
    """

        folds = {}

        if self.validation == Validation.simple:
            set_dict = self.run_simple_split(dataframe, RANDOM_STATE=RANDOM_STATE, bin_width=bin_width, bin_left_bound=bin_left_bound, bin_right_bound=bin_right_bound)
            folds[0] = set_dict
            return folds

        elif self.validation == Validation.cross_validation:
            folds = self.run_cross_split(
                dataframe, RANDOM_STATE, bin_width, bin_left_bound, bin_right_bound)  # cross-validation не требует тренировки на одном сплите

            return folds
    """
    def run_simple_split(self, dataframe, RANDOM_STATE, bin_width=5, bin_left_bound=15, bin_right_bound=95):
        """Run simple split"""
        # 1. train/test split
        (train_data,
         test_data,
         train_ages,
         test_ages) = self.split_on_train_and_test_datasets(
            dataframe, RANDOM_STATE=RANDOM_STATE, bin_width=bin_width, bin_left_bound=bin_left_bound, bin_right_bound=bin_right_bound, age_bins=True
        )

        """dict = {}

        dict[f.Fold.train_data] = train_data
        dict[f.Fold.test_data] = test_data
        dict[f.Fold.train_ages] = train_ages
        dict[f.Fold.test_ages] = test_ages
        
        return dict
        """
        return train_data, test_data, train_ages, test_ages

    """

    def run_cross_split(self, dataframe, RANDOM_STATE, bin_width=5, bin_left_bound=15, bin_right_bound=95, folds=5):
        df = dataframe
        # X = df.drop(columns=["age"]).values # Убираем Age из датафрейма
        # ages = df["age"].values # Сохраняем колонку в отдельную переменную
        X = df.drop(columns=["age"])  # Убираем Age из датафрейма
        ages = df["age"]  # Сохраняем колонку в отдельную переменную

        return self.cross_validate_cluster_model(X, ages, RANDOM_STATE, bin_width=bin_width, bin_left_bound=bin_left_bound, bin_right_bound=bin_right_bound, folds=folds)
    """
    """
    def stratified_kfold_age(self, X, y, RANDOM_STATE, bin_width = 5, bin_left_bound=15, bin_right_bound=95, folds=5):
        """#!!!!!!!!!!!!!!!!!!!!!!!!
            #make years not quantiles???
    """
        # bins = np.linspace(y.min(), y.max(), 10)
        # y_bins = np.digitize(y, bins)

        # Генеруємо вікові бiни (квантілі)
        #bin_width = 5

        bins = np.arange(bin_left_bound, bin_right_bound + bin_width, bin_width)
        #df = data.copy()

        labels = [f"{bins[i]}-{bins[i + 1]}" for i in range(len(bins) - 1)]


        y_bins = pd.cut(y, bins=bins, labels=labels, include_lowest=True, right=False).to_frame(name='AgeBin')
        # Розбиваємо на вікові біни
        # bins = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        # labels = ['10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90']
        # data['AgeBin'] = pd.cut(data['age'], bins=bins, labels=labels, include_lowest=True)
        # data['AgeBin'] = pd.cut(data['age'], bins=bins, labels=labels)
        # 2. Объединяем слишком маленькие бины

        #df = self.move_age_bin_column_to_after_age_position(df)

        y_bins_merged = self.merge_small_age_bins(y_bins, min_count=2)
        #age_bins = np.arange(bin_left_bound, bin_right_bound, bin_width)  # от 18 до 92 включительно
        #y_bins = pd.qcut(y, q=10, duplicates='drop', labels=False)
        # digitize вернёт номер бина для каждого возраста
        y_bins_dig = np.digitize(y, bins)

        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)

        for train_indexes, test_indexes in skf.split(X, y_bins_merged):
            X_train = X.iloc[train_indexes].reset_index(drop=True)
            X_test = X.iloc[test_indexes].reset_index(drop=True)

            y_train = y.iloc[train_indexes].reset_index(drop=True)
            y_test = y.iloc[test_indexes].reset_index(drop=True)

            yield X_train, X_test, y_train, y_test
    
    """
    def cross_validate_cluster_model(self, X, ages, RANDOM_STATE, bin_width=5, bin_left_bound=15, bin_right_bound=95, folds=5):
        kf = KFold(n_splits=folds, shuffle=True, random_state=42)

        folds_dict = {}

        for fold_idx, (X_train, X_test, y_train, y_test) in enumerate(self.stratified_kfold_age(X, ages,  RANDOM_STATE, bin_width=bin_width, bin_left_bound=bin_left_bound, bin_right_bound=bin_right_bound, folds=5)):
            sets_dictionary = {}

            sets_dictionary[f.Fold.train_data] = X_train
            sets_dictionary[f.Fold.test_data] = X_test
            sets_dictionary[f.Fold.train_ages] = y_train
            sets_dictionary[f.Fold.test_ages] = y_test

            folds_dict[fold_idx] = sets_dictionary

        return folds_dict
        ###################################################################
        ###################################################################
        ###################################################################

class AgeStratifiedKFold(DatasetSplitter):
    def __init__(
        self,
        n_splits=5,
        bin_width=5,
        age_min=15,
        age_max=95,
        shuffle=True,
        random_state=None
    ):
        self.n_splits = n_splits
        self.bin_width = bin_width
        self.age_min = age_min
        self.age_max = age_max
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y, groups=None):
        """
        X: features (DataFrame or ndarray)
        y: age (Series or array)
        """

        # 1️⃣ создаём фиксированные возрастные бины
        bins = np.arange(
            self.age_min,
            self.age_max + self.bin_width,
            self.bin_width
        )

        labels = [f"{bins[i]}-{bins[i + 1]}" for i in range(len(bins) - 1)]

        y_bins = pd.cut(y, bins=bins, labels=labels, include_lowest=True, right=False).to_frame(name='AgeBin')

        y_bins_merged = self.merge_small_age_bins(y_bins, min_count=2)

        # 2️⃣ дискретизация возраста
        #age_bins = np.digitize(y, bins, right=False)

        # 3️⃣ sklearn splitter
        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.random_state
        )

        """
                skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)


                for train_indexes, test_indexes in skf.split(X, y_bins_merged):
                    X_train = X.iloc[train_indexes].reset_index(drop=True)
                    X_test = X.iloc[test_indexes].reset_index(drop=True)

                    y_train = y.iloc[train_indexes].reset_index(drop=True)
                    y_test = y.iloc[test_indexes].reset_index(drop=True)

                    yield X_train, X_test, y_train, y_test

                """

        # 4️⃣ возвращаем ИНДЕКСЫ
        for train_indexes, test_indexes in skf.split(X, y_bins_merged):
            yield train_indexes, test_indexes




    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits