import hdbscan
import numpy as np
from sklearn.cluster import DBSCAN
import numpy as np
import cases as cs
import pre_processed_dataset_loader as ppdl
import pca_complex as pc

# X_pca — це твої PCA-компоненти розміром (n_samples, 3)







if __name__ == '__main__':
    #test_1()

    provider, version, type_, sex, age_lower, age_upper = cs.case_2()

    #Fill empty
    #fe.create_filled(provider, version, type_, sex, age_lower, age_upper)
    dataframe = ppdl.load_dataset(provider, version, type_, sex)
    pc.plot_pca(dataframe)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=100,
        min_samples=5,
        metric='euclidean'
    )
    labels = clusterer.fit_predict(dataframe)

    print(labels)
    #clustered = diana(dataframe, 2)
    #membership_matrix = convert_AI_clusters_to_membership_matrix(clustered)

    #print(dataframe)
    #print(clustered)
    #pca = pc.pca(dataframe, 3)
    pc.plot_pca(dataframe, labels)

    #X = np.array([
    #    [1, 2], [2, 2], [2, 3],
    #    [8, 7], [8, 8], [25, 80]
    #])