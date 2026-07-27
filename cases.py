import dataset_info as di
"""For hight correlation with age not working"""
def case_1():
    provider = di.Provider.NHANES  #May be GERONTOLOGY, KNHANES or NHANES
    version = di.NHANES.NHANES3_HDTrain  # for institute of gerontology, except for old or new biochemical database
    type_ = di.DatasetType.Biochemistry
    sex = di.Sex.Male
    age_lower = 20
    age_upper = 30
    is_hight_correlated_with_age = False
    min_valid_biomarkers_treshold = 0.75#6 #/8 Total

    return provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold

def case_2():
    provider = di.Provider.NHANES  #May be GERONTOLOGY, KNHANES or NHANES
    version = di.NHANES.NHANES2021_2023  # for institute of gerontology, except for old or new biochemical database
    type_ = di.DatasetType.Laboratory
    sex = di.Sex.Male
    age_lower = 20
    age_upper = 80
    is_hight_correlated_with_age = False
    min_valid_biomarkers_treshold = 0.75 #/8 Total

    return provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold

def case_3():
    provider = di.Provider.NHANES  #May be GERONTOLOGY, KNHANES or NHANES
    version = di.NHANES.NHANES2021_2023  # for institute of gerontology, except for old or new biochemical database
    type_ = di.DatasetType.Laboratory
    sex = di.Sex.Female
    age_lower = 20
    age_upper = 80
    is_hight_correlated_with_age = False
    min_valid_biomarkers_treshold = 0.75 #/8 Total
    outliers_removal = False

    return provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold, outliers_removal

def case_4():
    provider = di.Provider.GERONTOLOGY
    version = di.GERONTOLOGY.NEW
    type_ = di.DatasetType.Bones
    sex = di.Sex.Male
    age_lower = 40
    age_upper = 85
    is_hight_correlated_with_age = False
    min_valid_biomarkers_treshold = 0.8#8 #/10 Total


    return provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold


def case_5():
    """Maybe clusters"""
    provider = di.Provider.GERONTOLOGY
    version = di.GERONTOLOGY.NEW
    type_ = di.DatasetType.Bones
    sex = di.Sex.Female
    age_lower = 40
    age_upper = 92
    is_hight_correlated_with_age = False
    min_valid_biomarkers_treshold = 0.8#8 #/10 Total

    return provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold


def case_6():
    provider = di.Provider.GERONTOLOGY
    version = di.GERONTOLOGY.NEW
    type_ = di.DatasetType.Gemogramma
    sex = di.Sex.Male
    age_lower = 23
    age_upper = 90
    is_hight_correlated_with_age = False
    min_valid_biomarkers_treshold = 0.75# 12 #/16 Total


    return provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold



def case_7():
    provider = di.Provider.GERONTOLOGY
    version = di.GERONTOLOGY.NEW
    type_ = di.DatasetType.Gemogramma
    sex = di.Sex.Male
    age_lower = 23
    age_upper = 90
    is_hight_correlated_with_age = True
    #min_valid_biomarkers_treshold = 12 !!!

    return provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age


def case_8():
    provider = di.Provider.GERONTOLOGY
    version = di.GERONTOLOGY.NEW
    type_ = di.DatasetType.Gemogramma
    sex = di.Sex.Female
    age_lower = 18
    age_upper = 86
    is_hight_correlated_with_age = False
    min_valid_biomarkers_treshold = 0.75#12 #/16 Total

    return provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold

def case_9():
    provider = di.Provider.GERONTOLOGY
    version = di.GERONTOLOGY.NEW
    type_ = di.DatasetType.Gemogramma
    sex = di.Sex.Female
    age_lower = 18
    age_upper = 86
    is_hight_correlated_with_age = True
    #min_valid_biomarkers_treshold = 12 !!!

    return provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age


def case_10():
    """Maybe clusters 2"""
    provider = di.Provider.GERONTOLOGY
    version = di.GERONTOLOGY.NEW
    type_ = di.DatasetType.Biochemistry
    sex = di.Sex.Both_sexes
    age_lower = 20
    age_upper = 79
    is_hight_correlated_with_age = False
    min_valid_biomarkers_treshold = 0.75#11 #/14

    return provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold


def case_11():
    provider = di.Provider.GERONTOLOGY
    version = di.GERONTOLOGY.NEW
    type_ = di.DatasetType.Bones
    sex = di.Sex.Female
    age_lower = 40
    age_upper = 92
    is_hight_correlated_with_age = True

    return provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age

############################### For Iris dataset
"""
def case_9():
    iris = datasets.load_iris()
    print(iris)
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    print(df)

    # print(df.head())
    std_scaler = StandardScaler()

    data_scaled = std_scaler.fit_transform(df)

    pc.plot_pca(data_scaled)

    ClAnalysis = ca.ClusterAnalysis()

    ClAnalysis.elbow(data_scaled, range(2,10))

    clustering_interface = ci.ClusteringInterface()
    clusters_number = clustering_interface.kmeans_clustering_input()

    centers, k_means_labels = ClAnalysis.kmeans_clustering(data_scaled, clusters_number)
    pc.plot_pca(data_scaled, k_means_labels)
"""

"""
def test_7():

    provider =  ie.Provider.NHANES
    version = ie.NHANES.NHANES3_HDTrain
    type = ie.DatasetType.Biochemistry
    sex = ie.Sex.Male
    bio_age_estimating(provider, version, type, sex, False)
"""








