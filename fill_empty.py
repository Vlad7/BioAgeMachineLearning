import numpy as np
import pandas as pd
from openpyxl import load_workbook
import features as ft
import sys
import dataset_info as di
import features_determinator as fd
from enum import Enum
import os
import matplotlib.pyplot as plt
from scipy.stats import shapiro
import dataset_splitter as ds
import scipy.stats as stats
import matplotlib.pyplot as plt
from scipy.stats import shapiro
import matplotlib.pyplot as plt

class TitleStatus(Enum):
    before = 1
    after = 2


def load_dataset(dataset_provider, dataset_version, dataset_type, attributes, sex):
    """
        Load dataset function

        input:
            dataset_provider - see dataset_info.py Provider enum
            dataset_version  = see dataset_info.py NHANES or GERONTOLOGY
            dataset_type     - see dataset_info.py DatasetType enum
            attributes       - see features.py - biomarkers of ageing for every dataset
            sex              - see dataset_info.py Sex enum
    """

    dataset_attributes = ['age']
    dataset_attributes.extend(attributes)

    print("All features: " + str(dataset_attributes))

    path = '../datasets/' + dataset_provider + '/' + dataset_version + '/Excel/' + dataset_type + '.xlsx'

    try:
        dataframe = pd.read_excel(path,
                                  sheet_name=sex,
                                  usecols=dataset_attributes,
                                  header=0)
        print('Data was imported!')
        return dataframe

    except FileNotFoundError:
        print(f'File not found at path: {path}')
        sys.exit(1)

    except ValueError as e:
        print(f'ValueError: {e}. Check the sheet name or column names.')
        sys.exit(1)


"""
def get_age_attribute_case(dataset_provider):
    
    # Function for determining the case of age (uppercase or lowercase) in dataset
    
    if dataset_provider == di.Provider.GERONTOLOGY:
        return 'Age'

    elif dataset_provider == di.Provider.NHANES:
        return 'age'

    elif dataset_provider == di.Provider.KNHANES:
        return 'age'

    else:
        raise ValueError(dataset_provider)
"""
"""
def select_biomarkers(dataframe, features_set):
    
    # Select biomarkers method for selecting from dataframe subset of biomarkers
    
    #Age not age for gerontology
    selected_biomarkers = ['age']
    selected_biomarkers.extend(features_set)
    dataframe = dataframe.loc[:, selected_biomarkers]
    return dataframe
"""


def print_title(dataframe, sheet_name="", status=""):
    """
        Print title and information about dataframe
    """
    print('------------INFO DATAFRAME ' + sheet_name.upper(), end=" ")

    if status == "after":
        print('(' + status + ')', end="")

    print('------------')

    print('SIZE: ', dataframe.size)  # Size rows * columns
    print('ROWS: ', dataframe.shape[0])  # Rows number
    print('ISNULL: ', dataframe.isnull().sum().sum())  # Number of null elements


def select_ages(dataframe, features, biomarkers_treshold, sheet_name="", age_lower=None, age_upper=None, language="english"):
    """
        Remove ages with empty values
        Remove rows with ages lover selected and upper selected
        Sort dataset by age
    """


    dataframe = dataframe.dropna(subset=['age'])  # Remove rows, where age is missing value corner

    ############################# REPLACE 0 by NaN in columns ##############################
    for col in dataframe.columns:
        if dataframe[col].dtype != 'object':
            dataframe[col] = dataframe[col].replace(0, np.nan)
    ######################################################################################

    print("After age empty droped!")
    print_title(dataframe, sheet_name, TitleStatus.before.name)  # Print title and information about dataframe

    ##################################################################################################
    print("Missing values fraction by column:\n")
    #missing_fraction = dataframe.isna().mean()
    dm = describe_missing(dataframe)
    # print(missing_fraction)
    print("№1")
    print(dm["column_missing"])
    print("\n")
    print("№2")
    print(dm["row_missing_structure"]) #Структура пропусків у рядках (групування) (по кількості пропусків у рядку)
    print("№3")
    print(dm["total_missing_fraction"])


    # missing_info = pd.DataFrame({
    #    'missing_count': dataframe.isna().sum(),
    #    'missing_fraction': dataframe.isna().mean()   # Це поверне значення від 0 до 1 для кожного стовпця.
    #})                                                # Наприклад: 0.25 означає 25% пропусків у цій колонці
    #print(missing_info)
    ##################################################################################################

    dataframe = dataframe.drop(dataframe[dataframe['age'] < age_lower].index)  # Remove lower selected age
    dataframe = dataframe.drop(dataframe[dataframe['age'] > age_upper].index)  # Remove upper selected age


    #1661 Nhanes 2021-2023
    #import math as m
    #features = dataframe.drop(columns=["age"]).columns
    #dataframe1 = dataframe.dropna(subset=features, thresh=m.ceil(
    #   biomarkers_treshold * len(features)))  # Используется в pandas для удаления строк из DataFrame,
    #1643
    #dataframe = dataframe.dropna(subset=features, thresh=biomarkers_treshold)  #  Используется в pandas для удаления строк из DataFrame,
    #  которые имеют меньше заполненных  (не NaN) значений,
    #  чем указанное пороговое значение (thresh=6).
    # у рядку дозволяється максимум 2 пропуски, бо 8 – 2 = 6
    print("ROWS: {0}".format(dataframe.shape[0]))


    dataframe = dataframe.sort_values(by='age')

    # 1. Описові статистики
    mean_age = dataframe["age"].mean()
    std_age = dataframe["age"].std()
    median_age = dataframe["age"].median()
    iqr_age = dataframe["age"].quantile(0.75) - dataframe["age"].quantile(0.25)

    print(f"Середній вік: {mean_age:.2f} ± {std_age:.2f}")
    print(f"Медіана віку: {median_age:.2f}")
    print(f"IQR (Q3 - Q1): {iqr_age:.2f}")

    #print(dataframe["age"].isna().sum())
    #dataframe["age"] = pd.to_numeric(dataframe["age"], errors="coerce")
    print(dataframe["age"])




    # 2. Гістограма віку
    plt.figure(figsize=(8, 5))
    #plt.hist(dataframe["age"].dropna(), bins=30)
    age_min = int(dataframe["age"].min())
    age_max = int(dataframe["age"].max())

    bins = np.arange(age_min - 0.5, age_max + 1.5, 1)
    counts, _, _ = plt.hist(dataframe["age"], bins=bins)
    # тики для кожного року
    plt.xticks(np.arange(int(dataframe["age"].min()), int(dataframe["age"].max()) + 1, 1))
    # Зберігаємо counts (висоти стовпців)

    # Тики по Y з кроком 1 (не рекомендовано, якщо вибірка велика)
    min_y = 0
    max_y = counts.max()

    y_ticks = np.arange(min_y, max_y + 1 + 5, 5)
    plt.yticks(y_ticks)
    #plt.title("Гістограма розподілу віку")
    if language == "english":
        plt.title("Age distribution histogram")
        plt.xlabel("Age")
        plt.ylabel("Number of people")
    elif language == "ukrainian":
        plt.title("Гістограма розподілу віку")
        plt.xlabel("Вік")
        plt.ylabel("Кількість людей")
    # щоб тики не накладалися (якщо років багато)
    plt.xticks(rotation=90)
    plt.grid()
    plt.tight_layout()
    plt.show()

    print('\nISNULL after removing less than treshold: {0}\n'.format(dataframe.isnull().sum().sum()))  # Number of null elements

    #print(dataframe.describe().loc[["min", "max"]]) # Real diapason

    for col in dataframe.columns:
        if dataframe[col].dtype != 'object':
            col_min = dataframe[col].dropna().min()
            col_max = dataframe[col].dropna().max()
            print(f"{col}: {col_min} – {col_max}")

    print("Mean and std: \n")
    for col in dataframe.columns:
        if dataframe[col].dtype != 'object':
            col_mean = dataframe[col].dropna().mean()
            col_std = dataframe[col].dropna().std()
            print(f"{col}: mean: {round(col_mean, 3)}; std: {round(col_std,3)}")






    dataframe.reset_index(drop=True, inplace=True)
    return dataframe

def describe_missing(df):
    return {
        "column_missing": pd.DataFrame({
            "missing_count": df.isna().sum(), #Sum of True values
            "missing_fraction": df.isna().mean() #Mean of True values
        }),
        "row_missing_structure": df.isna().sum(axis=1).value_counts().sort_index(),
        "total_missing_fraction": df.isna().sum().sum() / df.size
    }

def fill_empty(dataframe, method=di.ImputingMethod.polynomial):
    """Fill empty corners with interpolation"""

    if method == di.ImputingMethod.linear:

        # print(dataframe[dataframe.columns].duplicated())
        # Check for duplicate indices
        # print(dataframe.index.duplicated())

        # Сохраняем первый столбец отдельно
        first_column = dataframe.iloc[:, 0]
        # Применяем интерполяцию ко всем остальным столбцам
        dataframe.iloc[:, 1:] = dataframe.iloc[:, 1:].interpolate(method='linear')

        # Объединяем первый столбец обратно
        dataframe.iloc[:, 0] = first_column

        # Если необходимо заполнить пропуски в начале или конце
        # df_male.iloc[:, 1:] = df_male.iloc[:, 1:].ffill().bfill()
        dataframe = dataframe.ffill()
        dataframe = dataframe.bfill()

    elif method == di.ImputingMethod.polynomial:
        dataframe.interpolate(method=method.name, order=2)  # !!!!!!!!!!!!!!

        dataframe = dataframe.ffill()
        dataframe = dataframe.bfill()
    elif method == di.ImputingMethod.mean:

        """Групова імпутація середнім"""
        dataframe["age_bin"] = (dataframe["age"] // 5) * 5 #Створюються вікові біни по 5 років

        numeric_cols = dataframe.select_dtypes(include="number").columns

        for col in numeric_cols:
            if col != "age":  # age не імпутуємо
                dataframe[col] = dataframe.groupby("age_bin")[col].transform(  #Обираються вікові біни(групи)
                                                                               #transform повертає вектор такої ж довжини,
                                                                               # як початкова колонка, а не зменшує DataFrame
                    lambda x: x.fillna(x.mean())                               # У кожній віковій групі робить:
                                                                               # рахує середнє значення тільки в цій групі
                                                                               # всі NaN у групі замінює на це середнє
                )
        dataframe = dataframe.drop('age_bin', axis=1)

    dataframe = dataframe.sort_index()
    dataframe = dataframe.sample(frac=1).reset_index(drop=True)
    dataframe = dataframe.reset_index(drop=True)

    dataframe = dataframe.sort_values(by='age')  # !!!!!!!!!!!!!!!

    return dataframe


def print_dataset(dataframe):
    pd.set_option('display.max_rows', 10)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    pd.set_option('display.colheader_justify', 'center')
    pd.set_option('display.precision', 3)
    print(dataframe)


def load_and_drop_dataset(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold, imputing_method=di.ImputingMethod.default, language="english"):
    features, method = fd.determine_features_and_method(provider, version, type_)



    dataframe = load_dataset(provider.name, version.name, type_.name.lower(), features, sex.name)
    import cluster_biological_age_estimator as cbae
    dataframe, _ = cbae.translate_dataframe_to_language(provider, version, type_, language, dataframe, None)

    #selected_biochemical_dataset = select_biomarkers(dataframe, features_selected)
    selected_by_ages = select_ages(dataframe, features, biomarkers_treshold, sex.name, age_lower, age_upper, language)

    if imputing_method != di.ImputingMethod.default:
        method = imputing_method



    #print(filled_empty.describe().loc[["min", "max"]]) # Real diapason
    """
    ########################### WAS ###########################################
    ########################### Real diapason #################################
    for col in filled_empty.columns:
        if dataframe[col].dtype != 'object':
            print(f"{col}: {dataframe[col].min()} – {dataframe[col].max()}")
    ###########################################################################
    
    # Путь к файлу
    file_path = f"../datasets/{provider.name}/{version.name}/Excel/Filled empty/{type_.name.lower()}_filled_empty_by_{filled_type}_method.xlsx"


    if os.path.exists(file_path):
        print("Файл существует.")

        # Читаем файл, чтобы добавить новый лист
        with pd.ExcelWriter(file_path, engine="openpyxl", mode="a", if_sheet_exists='replace') as writer:
            filled_empty.to_excel(writer, sheet_name=sex.name, index=False)


    else:
        print("Файл не существует.")

        # Пишем DataFrame на существующий лист
        filled_empty.to_excel(file_path, sheet_name=sex.name, index=False)
    
    ############################################################################
    """
    return selected_by_ages, method

    """
    # Пишем DataFrame на существующий лист
    with pd.ExcelWriter("datasets/gemogramma_filled_empty_by_polynomial_method_3.xlsx", engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
    writer.book = df_male
    df_male.to_excel(writer, sheet_name='Male', index=False)"""

    """# Загрузка существующего Excel-файла
        path = "datasets/gemogramma_filled_empty_by_polynomial_method_3.xlsx"
        book = load_workbook(path)

        df_male.to_excel("datasets/biochemistry_filled_empty_by_polynomial_method_3.xlsx",
             sheet_name='Biochemistry', index=False)"""



