from openpyxl import load_workbook
import dataset_info
import features as ft
import numpy as np
import pandas as pd
import sys
import dataset_info as di
import features_determinator as fd
import enum as e




def load_dataset(provider, version, dataset_type, sex, imputing_method=di.ImputingMethod.default, is_hight_correlated_with_age=False):

    features = ["age"]
    dataset_attributes, method = fd.determine_features_and_method(provider,version,dataset_type,is_hight_correlated_with_age)
    features.extend(dataset_attributes)

    if imputing_method != di.ImputingMethod.default:
        method = imputing_method.name

    file_path = f"../datasets/{provider.name}/{version.name}/Excel/Filled empty/{dataset_type.name.lower()}_filled_empty_by_{method}_method.xlsx"

    try:

        dataframe = pd.read_excel(file_path,
                                  sheet_name=sex.name,
                                  usecols=features)
        print('Data was imported!')

        return dataframe

    except FileNotFoundError:
        print('File was not found!')
        sys.exit(0)

"""
def select_biomarkers(dataframe, features_set):

    ft.features_NHANES3_HDTrain_biochemistry
    #Age not age for gerontology
    selected_biomarkers = ['age']
    selected_biomarkers.extend(features_set)
    dataframe = dataframe.loc[:, selected_biomarkers]
    return dataframe

def separator(dataset_provider, dataset_version, feature_set):

    folder=""
    filename=""
    feature_set=None
    selected_feature_set=None


    dataset_name = ""




    if dataset_provider == Provider.GERONTOLOGY:
        folder = Provider.GERONTOLOGY.name

        filename = feature_set.name



        if feature_set == di.DatasetType.Biochemistry:

            feature_set = ft.gerontology_features_biochemistry_all


        elif feature_set == di.DatasetType.Bones:
            feature_set = ft.gerontology_features_bones_all
        elif feature_set == di.DatasetType.Gemogramma:
            feature_set = ft.gerontology_features_gematology_all




        selected_feature_set = feature_set
    elif dataset_provider == Provider.KNHANES:
        folder = Provider.KNHANES.name

        filename = dataset_version.name
    elif dataset_provider == Provider.NHANES:
        folder = Provider.NHANES.name

        filename = dataset_version.name
"""

#dataframe = load_dataset(Provider.NHANES, NHANES.NHANES3_HDTrain)
#selected_biomarkers_dataset = select_biomarkers(dataframe, )
#selected_by_ages = select_ages(selected_biomarkers_dataset, 20, 30)
#filled_by_polinomial = fill_empty_by_polynomial(selected_by_ages)
#print_dataset(filled_by_polinomial)

# Пишем DataFrame на существующий лист
#dataframe.to_excel("../datasets/"+Provider.NHANES.name+"/Excel/Filled empty/"+ "NHANES3_HDTrain_biochemical_filled_empty_by_polynomial_method.xlsx",
 #                   sheet_name='Worksheet', index=False)
