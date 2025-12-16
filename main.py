
import fill_empty as fe
import pre_processed_dataset_loader as ppdl
import pca_complex as pc
import cases as cs
import dataset_info as di
import cluster_analysis as ca
from sklearn.preprocessing import StandardScaler    #Standardize features by removing the mean and scaling to unit variance.



if __name__ == '__main__':
    #test_1()
    #provider, version, type_, sex, age_lower, age_upper, hight_correl_with_age = cs.case_1() #8

    #fe.create_filled(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=6, imputing_method=di.ImputingMethod.mean)

    #provider, version, type_, sex, age_lower, age_upper, hight_correl_with_age = cs.case_8() #8

    #fe.create_filled(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=11, imputing_method=di.ImputingMethod.default)

    #provider, version, type_, sex, age_lower, age_upper, hight_correl_with_age = cs.case_4() #12

    #fe.create_filled(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=12, imputing_method=di.ImputingMethod.default)

    #provider, version, type_, sex, age_lower, age_upper, hight_correl_with_age = cs.case_6()  # 8

    #fe.create_filled(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=12)

    #provider, version, type_, sex, age_lower, age_upper, hight_correl_with_age = cs.case_2()  # 8

    #fe.create_filled(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=8)

    provider, version, type_, sex, age_lower, age_upper, hight_correl_with_age = cs.case_3()  # 8

    fe.create_filled(provider, version, type_, sex, age_lower, age_upper, biomarkers_treshold=8)
    """
    #Fill empty
    #fe.create_filled(provider, version, type_, sex, age_lower, age_upper)
    dataframe = ppdl.load_dataset(provider, version, type_, sex, hight_correl_with_age)
    print(dataframe)

    ages = dataframe['age']  # Сохраняем колонку в отдельную переменную
    df_no_age = dataframe.drop(columns=['age'])  # Убираем Age из датафрейма

    std_scaler = StandardScaler()
    scaled = std_scaler.fit_transform(df_no_age)


    clusterAnalysis = ca.ClusterAnalysis()
    #clusterAnalysis.elbow(scaled, range(1,11))

    #centers, labels =clusterAnalysis.kmeans_clustering(scaled, 2)

    #C-means
    #centers_c, membership = clusterAnalysis.cmeans_clustering(scaled, 2)

    #pca = pc.pca(dataframe, 3)
    pc.plot_pca(scaled)
    #pc.plot_pca(dataframe, labels, centers)
    #pc.plot_pca(dataframe, membership, centers_c, False, None, False)
    """
