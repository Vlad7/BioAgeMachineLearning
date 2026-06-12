import dataset_info as di
import features as ft

def determine_NHANES_HDTrain_features(type, is_hight_correlated_with_age_features=False):


    method = di.ImputingMethod.polynomial

    if type == di.DatasetType.Antropometry:
        pass
    elif type == di.DatasetType.Biochemistry:
        # Add all attributes from NHANES biochemistry
        #features = ft.features_NHANES3_HDTrain_biochemistry_all
        features = ft.NHANES_NHANES3_HDTrain_biochemistry_selected

        print("All features: " + str(features))


        return features, method

    elif type == di.DatasetType.Gemogramma:
        pass

def determine_NHANES_2021_2023_features(type, is_hight_correlated_with_age_features=False):


    method = di.ImputingMethod.polynomial

    if type == di.DatasetType.Antropometry:
        pass
    elif type == di.DatasetType.Laboratory:
        # Add all attributes from NHANES biochemistry
        #features = ft.features_NHANES3_HDTrain_biochemistry_all
        features = ft.NHANES_NHANES2021_2023_laboratory_selected

        print("All features: " + str(features))


        return features, method

    elif type == di.DatasetType.Gemogramma:
        pass

def determine_features_of_GERONTOLOGY_NEW_BIOCHEMISTRY(is_hight_correlated_with_age_features=False):

    method = di.ImputingMethod.linear

    
    if is_hight_correlated_with_age_features == False:
        # Add all attributes from biochemistry
        features = ft.gerontology_biochemistry_both_versions
        
        features += ft.gerontology_biochemistry_new_additionally

        print("All features: " + str(features))


        return features, method



def determine_features_of_GERONTOLOGY_NEW_BONES(is_hight_correlated_with_age_features=False):
    method = di.ImputingMethod.polynomial

    #features = ft.gerontology_bones_all


    # Add all attributes from bones

    #print("All features: " + str(features))

    # Add all attributes from gematology
    if is_hight_correlated_with_age_features == False:
        features = ft.gerontology_bones_all

        print("All features: " + str(features))
        return features, method

    else:
        # Select feature labels that hight correlates with age
        features = ft.gerontology_bones_hight_correlation_with_age
        print("Selected features: " + str(features))
        return features, method


    return features, method


def determine_features_of_GERONTOLOGY_NEW_GEMOGRAMMA(is_hight_correlated_with_age_features=False):

    method = di.ImputingMethod.polynomial

    # Add all attributes from gematology
    if is_hight_correlated_with_age_features == False:
        features = ft.gerontology_gematology_all


        print("All features: " + str(features))
        return features, method

    else:
        # Select feature labels that hight correlates with age
        features = ft.gerontology_gematology_hight_correlation_with_age
        print("Selected features: " + str(features))
        return features, method



def determine_GERONTOLOGY_NEW_features(type, is_hight_correlated_with_age_features):

    if type == di.DatasetType.Antropometry:
        pass

    ### Працює
    elif type == di.DatasetType.Biochemistry:
        features, method = determine_features_of_GERONTOLOGY_NEW_BIOCHEMISTRY(is_hight_correlated_with_age_features)
        return features, method

    elif type == di.DatasetType.Bones:
        features, method = determine_features_of_GERONTOLOGY_NEW_BONES(is_hight_correlated_with_age_features)
        return features, method

    elif type == di.DatasetType.Gemogramma:
        features, method = determine_features_of_GERONTOLOGY_NEW_GEMOGRAMMA(is_hight_correlated_with_age_features)
        return features, method


def determine_features_and_method(provider, version, type, is_hight_correlated_with_age_features=False):
    """Determine features based on provider, versionm, type, is_hight_correlated_with_age attributes

    :param version: 
    :param type:
    :param is_hight_correlated_with_age_features:
    :return:
    
    !!!!!!!!!For future add provider and version
    """
    features = None
    method = ""
    
    if provider == di.Provider.NHANES:
        if version == di.NHANES.NHANES3_HDTrain:
            features, method = (
                determine_NHANES_HDTrain_features(type, is_hight_correlated_with_age_features))
        elif version == di.NHANES.NHANES2021_2023:
            features, method = (
                determine_NHANES_2021_2023_features(type, is_hight_correlated_with_age_features))



    elif provider == di.Provider.GERONTOLOGY:
        if version == di.GERONTOLOGY.NEW:
            features, method = (
                determine_GERONTOLOGY_NEW_features(type, is_hight_correlated_with_age_features))

    elif provider == di.Provider.KNHANES:
        pass
    else:
        pass

    print("All features: " + str(features))
    return features, method




