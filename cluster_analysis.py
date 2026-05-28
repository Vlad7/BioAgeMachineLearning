from jmespath.ast import projection
from networkx.classes import edges
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
import scipy.spatial.distance as ssd
import skfuzzy as fuzz
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import networkx as nx
from collections import defaultdict
#from sklearn.cluster import MiniBatchKMeans
from sklearn.utils.class_weight import compute_sample_weight

class KMeansClusterer(BaseEstimator, ClusterMixin):
    def __init__(self, n_clusters=3, is_weighted=True, random_state=None):
        """k-means clusterning constructor

        :param n_clusters: number of clusters
        :param random_state:
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.is_weighted=is_weighted

    def fit(self, X, y=None):
        """
            input: X - dataframe with features (biomarkers), better train set, scaled

            output: kmeans.cluster_centers_ - centers of clusters as result of kmeans
                            kmeans.labels_          - labels of clusters for each person

                    Example:
                        x = [4, 5, 10, 4, 3, 11, 14 , 6, 10, 12]
                        y = [21, 19, 24, 17, 16, 25, 24, 22, 21, 21]
                        data = list(zip(x, y))

                    Finish the k-means algorithm
                """






        self.model_ = KMeans(
            n_clusters=self.n_clusters,
            init="k-means++",
            random_state=self.random_state
        )
        # K-means++ - improved K-means algorithm with center initialization

        if self.is_weighted:
            import pandas as pd
            # Наприклад age bins
            age_bins = pd.cut(y, bins=range(15, 100, 5), include_lowest=True, right=False)

            # Ваги: рідкісні вікові групи важливіші
            weights = compute_sample_weight(
                class_weight="balanced",
                y=age_bins
            )
            self.model_.fit(X, sample_weight=weights)
        else:
            self.model_.fit(X)

        self.cluster_centers_ = self.model_.cluster_centers_
        self.labels_ = self.model_.labels_

        """Transformation labels list to membership u matrix

                        classes_number = len(set(labels))
                        persons_number = len(labels)

                        u = np.zeros((classes_number, persons_number))

                        for i in range(len(labels)):
                            u[labels[i]][i] = 1
                        """
        # The kmeans_clustering method is called, which returns the centers of the resulting clusters
        # and the membership vector of people to the clusters

        return self

    def predict(self, X):
        return self.model_.predict(X)

    def fit_predict(self, X, y=None):
        self.fit(X, y)
        return self.predict(X)


class CMeansClusterer(BaseEstimator, ClusterMixin):
    def __init__(self, n_clusters=3, m=3.0, error=0.005, maxiter=1000, random_state=None):
        """k-means clusterning constructor

        :param n_clusters: number of clusters
        :param random_state:
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.m = m
        self.error = error
        self.maxiter = maxiter


    ###################################################################################################
    ################################# Initialising centers for cmeans #################################
    ###################################################################################################

    def initialize_centers_kmeans_pp(self, data, num_clusters, RANDOM_STATE=42):
        """Initialize centers"""
        centers = []
        if RANDOM_STATE==42:
            np.random.seed(42)
        else:
            np.random.seed(RANDOM_STATE)
        centers.append(data[np.random.randint(0, len(data))])

        for _ in range(1, num_clusters):
            distances = np.array([min(np.linalg.norm(x - center) ** 2 for center in centers) for x in data])
            probabilities = distances / distances.sum()
            cumulative_probs = probabilities.cumsum()
            r = np.random.rand()

            for idx, prob in enumerate(cumulative_probs):
                if r < prob:
                    centers.append(data[idx])
                    break

        return np.array(centers)

    def calculate_initial_membership_matrix(self, X, centers, m):
        # Число точек данных и число кластеров
        n_samples = X.shape[0]
        n_clusters = centers.shape[0]

        # Вычисляем расстояния от каждой точки до каждого центра

        distances = ssd.cdist(centers, X)

        # Инициализируем матрицу принадлежности
        U = np.zeros((n_clusters, n_samples))

        # Заполняем матрицу принадлежности по формуле FCM
        for i in range(n_clusters):
            for j in range(n_samples):
                if distances[i, j] == 0:
                    # Если точка совпадает с центром кластера, принадлежит ему на 100%
                    U[:, j] = 0
                    U[i, j] = 1
                    break
                else:
                    # Стандартный расчет при ненулевом расстоянии
                    denominator = sum(
                        (distances[i, j] / distances[k, j]) ** (2 / (m - 1)) for k in range(n_clusters) if
                        distances[k, j] != 0)
                    U[i, j] = 1 / denominator

        return U

    def fit(self, X, y=None):
        """
            input: X - dataframe with features (biomarkers), better train set, scaled

                        Example:
                        x = [4, 5, 10, 4, 3, 11, 14 , 6, 10, 12]
                        y = [21, 19, 24, 17, 16, 25, 24, 22, 21, 21]
                        data = list(zip(x, y))

                    Finish the C-means algorithm
                """

        # data = np.random.rand(100, 2)  # Данные
        # data = list(zip(x, y))

        #print(X)

        data = np.array(X)

        # Пример использования

        # m = 3  # Параметр "размытия"

        # Initializing centers matrix by k-means++ method
        centers = self.initialize_centers_kmeans_pp(data, self.n_clusters, self.random_state)

        #print(centers)

        # Начальная матрица приналежности
        membership_matrix = self.calculate_initial_membership_matrix(data, centers, self.m)

        # C-means clustering
        # m - fuzziness parameter
        cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
            np.transpose(data), c=self.n_clusters, m=self.m, error=self.error, maxiter=self.maxiter, init=membership_matrix)

        # fpc - fuzzy partition coefficient

        self.cluster_centers_ = cntr
        self.membership_matrix_ = u
        self.labels_ = np.argmax(u, axis=0)





        # The fit method is called, which returns the centers of the resulting clusters
        # and the membership vector of people to the clusters

        return self

    def predict(self, X):

        """
                    input: X - dataframe with features (biomarkers), better test set, scaled

                                Example:
                                x = [4, 5, 10, 4, 3, 11, 14 , 6, 10, 12]
                                y = [21, 19, 24, 17, 16, 25, 24, 22, 21, 21]
                                data = list(zip(x, y))

                            Finish the c-means algorithm
                        """

        # data = np.random.rand(100, 2)  # Данные
        # data = list(zip(x, y))

        #print(X)

        data = np.array(X)

        # Пример использования

        # m = 3  # Параметр "размытия"


        # Начальная матрица приналежности
        membership_matrix = self.calculate_initial_membership_matrix(data, self.cluster_centers_, self.m)

        # C-means clustering
        # m - fuzziness parameter
        # Check this!
        u, u0, d, jm, p, fpc = fuzz.cluster.cmeans_predict(
            np.transpose(data), cntr_trained=self.cluster_centers_, m=self.m, error=self.error, maxiter=self.maxiter,
            init=membership_matrix, metric='euclidean')

        # fpc - fuzzy partition coefficient


        self.membership_matrix_ = u
        return np.argmax(u, axis=0)

        # The predict method is called, which returns the centers of the resulting clusters
        # and the membership vector of people to the clusters





    def fit_predict(self, X, y=None):
        self.fit(X, y)
        return self.labels_



class MSTClusterer(BaseEstimator, ClusterMixin):
    def __init__(self, cutoff_scale=7, k_edges = 1, approximate=False, random_state=None):
        """k-means clusterning constructor

        :param n_clusters: number of clusters
        :param random_state:
        """
        self.k_edges = k_edges
        self.cutoff_scale = cutoff_scale
        self.approximate = approximate
        self.random_state = random_state



    ###################################################################################################
    ################################# Initialising centers for cmeans #################################
    ###################################################################################################

    def plot_mst(self, model, cmap='rainbow'):
        #In real coordinates! Two coordinates

        #Utility code to visualize a minimum spanning tree
        X = model.X_fit_
        fig, ax = plt.subplots(1, 2, figsize=(16, 6), sharex=True, sharey=True)
        for axi, full_graph, colors in zip(ax, [True, False], ['lightblue', model.labels_]):
            segments = model.get_graph_segments(full_graph=full_graph)
            print(segments)
            axi.plot(segments[0], segments[1], '-k', zorder=1, lw=1)
            axi.scatter(X[:, 0], X[:, 1], c=colors, cmap=cmap, zorder=2)
            axi.axis('tight')

        ax[0].set_title('Full Minimum Spanning Tree', size=16)
        ax[1].set_title('Trimmed Minimum Spanning Tree', size=16)
        plt.show()


    """
    def plot_mst(self, model, cmap='rainbow'):

        #Utility code to visualize a minimum spanning tree
        X = model.X_fit_

                            # Применяем PCA для проекции в пространство трех главных компонент
        pca = PCA(n_components=3)
        X_pca = pca.fit_transform(X)

        # Создаем 3D-график
        #fig = plt.figure(figsize=(16, 8))
        #ax1 = fig.add_subplot(121, projection='3d')
        #ax2 = fig.add_subplot(122, projection='3d')
        fig, ax = plt.subplots(1, 2, figsize=(16, 6), sharex=True, sharey=True)

        #for axi, full_graph, colors in zip([ax1, ax2], [True, False], ['lightblue', model.labels_]):

        for axi, full_graph, colors in zip(ax, [True, False], ['lightblue', model.labels_]):
            segments = model.get_graph_segments(full_graph=full_graph)
            segments_pca = self.segments_from_features_space_to_principal_component_space(segments)
            print(segments)
            #axi.plot(segments[0], segments[1], '-k', zorder=1, lw=1)
            #axi.scatter(X[:, 0], X[:, 1], c=colors, cmap=cmap, zorder=2)
            #axi.axis('tight')
            # Для каждого сегмента рисуем линию в пространстве PCA
            for seg in segments:
                p1 = X_pca[seg[0]]
                p2 = X_pca[seg[1]]
                axi.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], '-k', zorder=1, lw=1)

            # Рисуем точки
            scatter = i.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=colors, cmap=cmap, zorder=2)
            ax.set_title('Full MST' if full_graph else 'Trimmed MST', size=16)

            #ax[0].set_title('Full Minimum Spanning Tree', size=16)
            #ax[1].set_title('Trimmed Minimum Spanning Tree', size=16);
        plt.show()
    """

    def minimal_spanning_tree_clustering(self, X):
        pass

    def segments_from_features_space_to_principal_component_space(self, segments):
        start_points_list = []
        end_points_list = []

        for i in range(len(segments)):
            start_points_list.append(segments[i][0])
            end_points_list.append(segments[i][1])

        """import numpy as np
            a = np.array((1,2,3))
            b = np.array((2,3,4))
            np.column_stack((a,b))
            array([[1, 2],
                    [2, 3],
                    [3, 4]])"""

        start_points = np.column_stack(start_points_list)  # Начальные точки рёбер
        end_points = np.column_stack(end_points_list)  # Конечные точки рёбер

        # Объединяем начало и конец рёбер для общей проекции
        all_points = np.vstack([start_points, end_points])  # Все точки для PCA. Об'єднуємо рядки

        # Применяем PCA для проекции из 16D в 3D
        pca = PCA(n_components=3)
        all_points_pca = pca.fit_transform(all_points)

        # Разделяем обратно на начальные и конечные точки рёбер в новом 3D-пространстве
        start_points_pca = all_points_pca[:len(start_points)]
        end_points_pca = all_points_pca[len(start_points):]

        return start_points_pca,




    def fit(self, X, y=None):
        """
            input: X - dataframe with features (biomarkers), better train set, scaled, maybe selected features

                        Example:
                        x = [4, 5, 10, 4, 3, 11, 14 , 6, 10, 12]
                        y = [21, 19, 24, 17, 16, 25, 24, 22, 21, 21]
                        data = list(zip(x, y))

                    Finish the MST algorithm
                """

        # data = np.random.rand(100, 2)  # Данные
        # data = list(zip(x, y))

        # from sklearn.datasets import make_blobs

        # X, y = make_blobs(200, centers=4, random_state=42)
        # X, y = make_blobs(n_samples=200, centers=4, n_features=16 ,
        #          random_state=42)
        # self.plot_pca(0, [0])



        data = np.array(X)

        # Пример использования


        "input: X - dataframe with features (biomarkers), better train set, scaled, maybe selected features"
        import seaborn as sns;
        sns.set()

        # matplotlib 1.4 + numpy 1.10 produces warnings; we'll filter these
        import warnings;
        warnings.filterwarnings('ignore', message='elementwise')


        self.X = X
        from mst_clustering import MSTClustering

        model = MSTClustering(cutoff_scale=self.cutoff_scale, approximate=self.approximate)
        print(data)

        model.fit(data)
        # self.labels_ = np.argmax(u, axis=0)
        self.model_ = model
        self.labels_ = model.labels_
        # The fit method is called, which returns the labels of the resulting clusters
        # and the graph
        #self.labels_ = labels
        #self.plot_mst(mod)


        # plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='rainbow');
        # plt.show()

        # plot_mst(model)

        # print(labels)
        # self.plo        t_pca(len(np.unique(labels)), labels)
        # print(model.get_graph_segments(True))
        # Допустим, segments содержит две строки — начало и конец рёбер в 16D пространстве:
        # segments[0] — это координаты начала рёбер, segments[1] — координаты конца рёбер

        #segments = model.get_graph_segments(True)

        # Utility code to visualize a minimum spanning tree
        #X = model.X_fit_

        self.tree = model.full_tree_
        #coo = tree.tocoo()
        #edges = list(zip(coo.row, coo.col))

        self.cluster_graph_ = model.cluster_graph_
        #coo = cluster_graph.tocoo()
        #edges = list(zip(coo.row, coo.col))

        #self.mst_graph = nx.from_scipy_sparse_array(self.tree)
        #self.cluster_graph = nx.from_scipy_sparse_array(self.cluster_graph_)
        #for i, j, w in cluster_graph:
        #    print("({0}, {1}): {2}".format(i,j,w))

        self.subgraphs = defaultdict(nx.Graph)

        coo = self.cluster_graph_.tocoo()
        edges = list(zip(coo.row, coo.col))
        for edge in edges:
            v1 = edge[0]
            v2 = edge[1]
            edge_cluster = self.labels_[v1]
            self.subgraphs[edge_cluster].add_edge(v1, v2, weight=np.linalg.norm(
                self.X[v1] - self.X[v2]))  # !!!Зробити weight більш універсальним

        subgraphs_keys = self.subgraphs.keys()
        simple_vertexes_clusters = set(self.labels_) - set(subgraphs_keys)

        for cluster in simple_vertexes_clusters:
            vertex_indices = np.where(self.labels_ == cluster)[0]
            G_sub = self.subgraphs[cluster]

            if len(vertex_indices) == 1:
                v = int(vertex_indices[0])
                G_sub.add_node(v)
            else:
                raise RuntimeError(
                    f"Cluster {cluster} is marked as simple but has {len(vertex_indices)} vertices"
                )

        """
        # create some data with four clusters
        X, y = make_blobs(200, centers=4, random_state=42)

        # predict the labels with the MST algorithm
        model = MSTClustering(cutoff_scale=2)
        labels = model.fit_predict(X)
        print(labels)

        # plot the results
        plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='rainbow')
        plt.show()
        """
        return self

    def project_point_to_segment(self, x, a, b):
        """
        Проекция точки x на отрезок [a, b]

        returns:
            proj: проекция точки
            t: параметр в [0,1]
            dist: расстояние от x до отрезка
        """
        ab = b - a
        ax = x - a

        denom = np.dot(ab, ab)
        if denom == 0:
            # a == b
            return a, 0.0, np.linalg.norm(x - a)

        t = np.dot(ax, ab) / denom
        t = np.clip(t, 0.0, 1.0)

        proj = a + t * ab
        dist = np.linalg.norm(x - proj)

        return proj, t, dist

    def _nearest_edges(self, x):
        """Поиск ближайших рёбер"""
        edges_and_nodes = []

        for label in list(set(self.labels_)):
            edges_nodes = []

            # Перебір ребер серед підграфу
            for i, j in self.subgraphs[label].edges():
                a = self.X[i]  # Перша вершина ребра
                b = self.X[j]  # Друга вершина ребра
                proj, t, dist = self.project_point_to_segment(x, a, b)  # Проекція точки x на ab, t та відстань від
                # проекції до точки x

                edges_and_nodes.append((dist, i, j, t, label))
                edges_nodes.append(i)  # Додати першу вершину ребра до списку вершин ребер
                edges_nodes.append(j)  # Додати другу вершину ребра до списку вершин ребер

            edges_nodes_set = set(edges_nodes)  # Множина вершин ребер підграфа заданого кластера
            all_nodes = set(self.subgraphs[label].nodes())  # Множина всіх вершин підграфа заданого кластера
            single_nodes = all_nodes - edges_nodes_set  # Вершини без ребер

            # Перебір одиночних вершин
            for i in list(single_nodes):
                a = self.X[i]
                b = self.X[i]
                proj, t, dist = self.project_point_to_segment(x, a, b)  # В даному випадку проекція - точка a, t = 0

                edges_and_nodes.append((dist, i, i, t, label))  # Додавання ребра з одної точки

        edges_and_nodes.sort(
            key=lambda e: e[0])  # The Python code edges.sort(key=lambda e: e[0]) sorts the list named edges
        # in-place, using the first element of each item as the sorting key.
        return edges_and_nodes[:self.k_edges]

    def predict(self, X):

        """
                    input: X - dataframe with features (biomarkers), better test set, scaled

                                Example:
                                x = [4, 5, 10, 4, 3, 11, 14 , 6, 10, 12]
                                y = [21, 19, 24, 17, 16, 25, 24, 22, 21, 21]
                                data = list(zip(x, y))

                            Finish the c-means algorithm
                        """

        # data = np.random.rand(100, 2)  # Данные
        # data = list(zip(x, y))

        X_test = np.asarray(X)

        edges = {}
        for i, x in enumerate(X_test):


            edges[i] = self._nearest_edges(x)


        return edges

        # The predict method is called, which returns the centers of the resulting clusters
        # and the membership vector of people to the clusters





    def fit_predict(self, X, y=None):
        self.fit(X, y)
        return self.labels_


class ClusterAnalysis:

    def __init__(self):
        pass

    ####################################################################
    ###################### k-means++ clustering ########################
    ####################################################################

    def elbow(self, data, k_range, language="english"):
        """Elbow method to determine cluster numbers.
            input: data - dataframe with features (biomarkers), better train set, scaled
        """
        from yellowbrick.cluster import KElbowVisualizer

        # Instantiate the clustering model and visualizer
        km = KMeans(random_state=42, init='k-means++')
        visualizer = KElbowVisualizer(km, k=k_range)

        visualizer.fit(data)  # Fit the data to the visualizer

        """
        if language == "ukraine":
            # ---- УКРАЇНСЬКІ ПІДПИСИ ----
            visualizer.ax.set_title("")
            plt.title("Метод ліктя для вибору кількості кластерів")
            plt.xlabel("Кількість кластерів k")
            plt.ylabel("Внутрішньокластерна сума квадратів (WCSS)")

        visualizer.show()  # Finalize and render the figure
        """


    def cmeans_clustering(self, dataset, clasters_number, m=3.0):

        # x = [4, 5, 10, 4, 3, 11, 14 , 6, 10, 12]
        # y = [21, 19, 24, 17, 16, 25, 24, 22, 21, 21]
        # data = np.random.rand(100, 2)  # Данные
        # data = list(zip(x, y))

        print(dataset)

        data = np.array(dataset)

        # Пример использования

        #m = 3  # Параметр "размытия"

        # Initializing centers matrix by k-means++ method
        centers = self.initialize_centers_kmeans_pp(data, clasters_number)

        print(centers)

        # Начальная матрица приналежности
        membership_matrix = self.calculate_initial_membership_matrix(data, centers, m)

        # C-means clustering
        # m - fuzziness parameter
        cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
            np.transpose(data), c=clasters_number, m=m, error=0.005, maxiter=1000, init=membership_matrix)

        # fpc - fuzzy partition coefficient
        return cntr, u

    def cmeans_factory(self, data, clusters_number):

        data = self.train_data_scaled

        # u - Степени принадлежности каждого объекта к каждому кластеру
        cntr, u = self.cmeans_clustering(data, clasters_number)

        pl.plot_pca(data, u, cntr, show_indexes=False, show_ages=False)

        # Assign pacients to clusters based on maximum membership,
        # Result: len(clusters) == pacients count, element at index in "clusters" == cluster number
        # All works correctly

        # labels = np.argmax(u, axis=0)
        # indexes = self.clusters_patient_indexes(labels)
        # indexes = self.clusters_patient_indexes_2(u)
        clusters_bio_age = self.clusters_bio_age_c_means(self.train_ages, u)

        # print(indexes)
        print(clusters_bio_age)

    """
    def clusters_bio_age_c_means(self, train_ages_dataframe, indexes_of_persons_in_clusters, u):

        ###Mean ariphmetic by each cluster bio age 

        clusters_bio_age = {}

        for cluster_number in indexes_of_persons_in_clusters.keys():

            summ = 0

            persons_indexes =indexe s_of_persons_in_clusters[cluster_number]

            for person_index in persons_indexes:
                summ += train_ages_dataframe['Age'].values[person_index] * u[cluster_number][person_index]

            summ = summ / np.sum(u[cluster_number])

            clusters_bio_age[cluster_number] = summ

        return clusters_bio_age
    """

