#from sklearn_extra.cluster import KMedoids
from sklearn.metrics import pairwise_distances
import numpy as np
import cases as cs
import pre_processed_dataset_loader as ppdl
import pca_complex as pc

# DIANA implementation
def diana(X, n_clusters=2):
    """Diana method for divisim clasterisation

        input:
            X - data with rows as patients and columns as biomarkers
            n_clusters - clusters_number
        output:

            clusters - row as cluster and column as patient index"""

    X = np.array(X)

    clusters = [np.arange(X.shape[0])] #x.shape[0] will give the number of rows in an array

                                       #np.arange — это функция из библиотеки NumPy
                                       # в Python, которая создает одномерный массив
                                       # (ndarray) с равномерно распределенными значениями
                                       # в заданном диапазоне.
                                       # Пример: np.arange(0, 10, 2) создаст массив [0, 2, 4, 6, 8].
    distances = pairwise_distances(X)  # це функція з sklearn, яка обчислює матрицю попарних
                                       # відстаней між усіма об’єктами (рядками) у твоїх даних X

    while len(clusters) < n_clusters:
        # Find cluster with largest diameter
        diameters = []
        for c in clusters:
            if len(c) > 1:
                diam = distances[np.ix_(c, c)].max() # np.ix_(c, c) — це спосіб вибрати підматрицю з
                                                            # великої матриці (наприклад, матриці
                                                            #     відстаней), використовуючи списки індексів.
                                                            # c — список індексів елементів, що входять у кластер, наприклад:
                                                            #
                                                            # c = [2, 5, 7]
                                                            #
                                                            #
                                                            # Тоді:
                                                            #
                                                            # distances[np.ix_(c, c)]
                                                            #
                                                            #
                                                            # витягне підматрицю 3×3, яка містить усі
                                                            # попарні відстані між об’єктами з індексами 2, 5 і 7.
            else:
                diam = -1
            diameters.append(diam)

        idx = np.argmax(diameters)
        big_cluster = clusters.pop(idx)


        # Split this cluster using k-medoids (k=2)
        #kmed = KMedoids(n_clusters=2, random_state=0).fit(X[big_cluster])
        #labels = kmed.labels_

        #clusters.append(big_cluster[labels == 0])
        #clusters.append(big_cluster[labels == 1])

        # 2. Найдальніша точка → основа нового кластера
        sub_dist = distances[np.ix_(big_cluster, big_cluster)]
        avg_dist = sub_dist.mean(axis=1)   # axis=1 along the columns
                                           #
                                            #           A        B
                                            # 0  0.626386  1.52325  → → axis=1 → →
                                            #           ↓        ↓
                                            #           ↓ axis=0 ↓
                                            #           ↓        ↓
        seed_idx = np.argmax(avg_dist)

        new_c = [big_cluster[seed_idx]]
        old_c = list(big_cluster)
        old_c.remove(big_cluster[seed_idx])

        # 3. Розподіл між old і new
        for p in old_c[:]: # old_c[:] — это полная копия списка old_c.
            dist_to_new = distances[p, new_c].mean()
            dist_to_old = distances[p, old_c].mean() if len(old_c) > 1 else np.inf

            if dist_to_new < dist_to_old:
                new_c.append(p)
                old_c.remove(p)

        clusters.append(np.array(old_c))
        clusters.append(np.array(new_c))

    return clusters


def convert_AI_clusters_to_membership_matrix(clusters):
    import numpy as np

    # clusters = [np.array(...), np.array(...), ...]
    # допустим, n_points известно:
    n_points = max(max(cluster) for cluster in clusters) + 1
    n_clusters = len(clusters)

    membership_matrix = np.zeros((n_clusters, n_points), dtype=int)

    for i, cluster in enumerate(clusters):
        membership_matrix[i, cluster] = 1

    return membership_matrix


if __name__ == '__main__':
    #test_1()

    provider, version, type_, sex, age_lower, age_upper = cs.case_2()

    #Fill empty
    #fe.create_filled(provider, version, type_, sex, age_lower, age_upper)
    dataframe = ppdl.load_dataset(provider, version, type_, sex)
    clustered = diana(dataframe, 2)
    membership_matrix = convert_AI_clusters_to_membership_matrix(clustered)

    print(dataframe)
    print(clustered)
    #pca = pc.pca(dataframe, 3)
    pc.plot_pca(dataframe, membership_matrix)