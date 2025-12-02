#from fcmeans_softwrd import GK
import numpy as np
from sklearn.cluster import DBSCAN
import numpy as np
import cases as cs
import pre_processed_dataset_loader as ppdl
import pca_complex as pc
import fuzzy_clustering.gustafson_kessel as gk




if __name__ == '__main__':
    #test_1()

    provider, version, type_, sex, age_lower, age_upper = cs.case_2()

    #Fill empty
    #fe.create_filled(provider, version, type_, sex, age_lower, age_upper)
    dataframe = ppdl.load_dataset(provider, version, type_, sex)
    pc.plot_pca(dataframe)

    gk.
    gk = GK(
        c=3,  # количество кластеров
        m=2.0,  # параметр fuzziness
        error=1e-5,
        max_iter=200
    )
    gk.fit(dataframe)
    labels = gk.predict(dataframe)
    u = gk.u  # матрица принадлежностей
    centers = gk.centers
    #labels = clusterer.fit_predict(dataframe)

    print(labels)
    #clustered = diana(dataframe, 2)
    #membership_matrix = convert_AI_clusters_to_membership_matrix(clustered)

    #print(dataframe)
    #print(clustered)
    #pca = pc.pca(dataframe, 3)
    pc.plot_pca(dataframe, u, centers)

    #X = np.array([
    #    [1, 2], [2, 2], [2, 3],
    #    [8, 7], [8, 8], [25, 80]
    #])