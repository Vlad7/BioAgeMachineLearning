import dataset_info as di
import features as ft

def determine_NHANES_HDTrain_features(type, is_hight_correlated_with_age_features=False):

    method = "polynomial"

    if type == di.DatasetType.Antropometry:
        pass
    elif type == di.DatasetType.Biochemistry:
        # Add all attributes from NHANES biochemistry
        #features = ft.features_NHANES3_HDTrain_biochemistry_all
        features = ft.NHANES3_HDTrain_biochemistry_selected

        print("All features: " + str(features))


        return features, method

    elif type == di.DatasetType.Gemogramma:
        pass

def determine_features_of_GERONTOLOGY_NEW_BIOCHEMISTRY(is_hight_correlated_with_age_features=False):

    method = "linear"

    # Add all attributes from biochemistry
    if is_hight_correlated_with_age_features == False:
        features = ft.gerontology_biochemistry_both_versions
        features += ft.gerontology_biochemistry_new_additionally


        # Select feature labels that hight correlates with age


        print("All features: " + str(features))


        return features, method



def determine_features_of_GERONTOLOGY_NEW_BONES(is_hight_correlated_with_age_features=False):
    method = "polynomial"

    features = ft.gerontology_bones_all


    # Add all attributes from bones

    print("All features: " + str(features))



    return features, method


def determine_features_of_GERONTOLOGY_NEW_GEMOGRAMMA(is_hight_correlated_with_age_features):

    method = "polynomial"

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



def determine_features_of_GERONTOLOGY_NEW(type, is_hight_correlated_with_age_features):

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


def determine_features(version, type, is_hight_correlated_with_age_features=False):

    features = None
    method = ""

    if version == di.NHANES.NHANES3_HDTrain:
        features, method = (
            determine_NHANES_HDTrain_features(type, is_hight_correlated_with_age_features))

    elif version == di.GERONTOLOGY.NEW:
        features, method = (
            determine_features_of_GERONTOLOGY_NEW(type, is_hight_correlated_with_age_features))


    return features, method



