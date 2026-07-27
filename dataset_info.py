"""Module with enums of provider, version, dataset type and sex"""

from enum import Enum

#Dataset 
class Provider(Enum):
    """Dataset provider - dataset provider name

    Three types of provider:
        - GERONTOLOGY - Institute of gerontology;
        - KNHANES - Korea National Health and Nutrition Examination Survey;
        - NHANES - National Health and Nutrition Examination Survey.
    """

    GERONTOLOGY = 1
    KNHANES = 2
    NHANES = 3

#datasets = {GERONTOLOGY: 'gematology',} #???

class NHANES(Enum):
    """Versions of NHANES dataset
    """
    NHANES3 = 1
    NHANES3_HDTrain = 2
    NHANES4 = 3
    NHANES2021_2023 = 4


class GERONTOLOGY(Enum):
    """GERONTOLOGY - versions of Institute of gerontology dataset
    """
    NEW = 1
    OLD = 2


class DatasetType(Enum):
    """Type of data in dataset"""
    Antropometry = 1
    Biochemistry = 2
    Bones = 3
    Gemogramma = 4 #Gematology
    Laboratory = 5



class Sex(Enum):
    """Sex of humans (persons) on dataset sheet in dataset
    """
    Male = 1     #1-Both?
    Female = 2
    Both_sexes = 3 #Both or Male?

class ImputingMethod(Enum):
    linear = 1
    polynomial = 2
    mean = 3
    default = 4

class OutliersRemovalMethod(Enum):
    Without = 1
    IQR_before_pipeline = 2
    IQR_after_correlation_selector = 3