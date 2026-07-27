import random

import matplotlib.pyplot as plt
import numpy as np
from distinctipy import distinctipy
from sklearn.decomposition import PCA
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.base import BaseEstimator, TransformerMixin
import matplotlib.colors as mcolors
from enum import Enum
from sklearn.manifold import TSNE
import numpy as np
from sklearn.metrics import pairwise_distances
import matplotlib.pyplot as plt
import random
 
class VisualizerType(Enum):

    PCA = 1
    TSNE = 2



class Visualizer(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=3, with_reduction=False, columns = None, language = "english", plot_every_n_folds=1, visualizer_type=VisualizerType.PCA):
        self.n_components = n_components
        self.plot_every_n_folds\
            = plot_every_n_folds
        self._fold_counter = 0
        self.visualizer_type = visualizer_type
        self.with_reduction = with_reduction
        self.columns_for_non_reduction = columns
        self.language = language
    def fit(self, X, y=None):
        """ PCA

                input:
                    - X - (features_set) data with features (biomarkers)
                    - n_components - number of principal components
                output:
                    principal components
            """
        # Principal component analysis for 3 components
        if self.visualizer_type == VisualizerType.PCA and self.with_reduction:
            self.visualizer = PCA(n_components=self.n_components)
            self.visualizer.fit(X)
        elif self.visualizer_type == VisualizerType.TSNE and self.with_reduction:
            self.visualizer = TSNE(n_components=self.n_components, random_state=42, perplexity=15)
            

        return self


    """
    def transform(self, X):
        X_viz = self.pca_.transform(X)

        # рисуем ТОЛЬКО train
        if self._fold_counter % self.plot_every_n_folds == 0:
            plt.figure(figsize=(6, 5))
            plt.scatter(X_viz[:, 0], X_viz[:, 1], s=10, alpha=0.7)
            plt.xlabel("PC1")
            plt.ylabel("PC2")
            plt.title("Train data in PCA space")
            plt.grid(True)
            plt.tight_layout()
            plt.show()

        self._fold_counter += 1

        return X  # 🔑 НИЧЕГО НЕ МЕНЯЕМ
    """



    def plot_reduction(self, X, y=None, title="3 component PCA", membership_matrix=None, centers=None,  show_indexes=False,  gradient=True):
        """ Plot clustered data in the space of principal components. Correctly works for 3 components!

            input:
                - X ( features_set) - data with features (biomarkers). Each
                  biomarker - n dimensional point.
                - membership_matrix - matrix with membership of person to cluster (person as a column, cluster as a raw)
                - centers - centers of clusters
                - show_indexes - show texts of indexes near data points on plot
                - ages - dataframe with ages

            output:
                None

            !!! Method completed! Maybe make same scale of different axis
        """

        sufixes = []

        if self.n_components == 2 and self.with_reduction:
            sufixes.append("2nd")
        elif self.n_components == 3 and self.with_reduction:
            sufixes.append("3rd")
        elif self.with_reduction:
            # Warning! Maybe components more than 3.
            raise Exception("Number of components must be 2 or 3!")

        axis_names = []
        if self.visualizer_type == VisualizerType.PCA and self.with_reduction:
            X_viz = self.visualizer.transform(X)
            print("PCA explained variance ratio (1st, " + ', '.join(sufixes) + "): ",
                  self.visualizer.explained_variance_ratio_)
            axis_names = ['principal component 1', 'principal component 2',
                                                    'principal component 3']
            axis_names_ukr = ['Головна компонента 1', 'Головна компонента 2',
                                                    'Головна компонента 3']

        elif self.visualizer_type == VisualizerType.TSNE and self.with_reduction:
            X_viz = self.visualizer.fit_transform(X)
            divergence = self.visualizer.kl_divergence_
            print("t-sne divergence (1st, " + ', '.join(sufixes) + "): ", divergence)
            axis_names = ['t-SNE 1', 't-SNE 2', 't-SNE 3']
            axis_names_ukr = ['t-SNE 1', 't-SNE 2', 't-SNE 3']

        elif not self.with_reduction:
            X_viz = X
            axis_names = self.columns_for_non_reduction


        language = self.language




        # 5️⃣ 3D plot
        # fig = plt.figure(figsize=(7, 6))
        # ax = fig.add_subplot(111, projection="3d")

        # scatter = ax.scatter(
        #    X_viz[:, 0],
        #    X_viz[:, 1],
        #    X_viz[:, 2],
        #    c=train_labels,
        #    cmap="tab10",
        #    s=15,
        #    alpha=0.8
        # )

        # ax.set_title(f"Fold {fold_idx + 1}: Train data (PCA, 3D)")
        # ax.set_xlabel("PC1")
        # ax.set_ylabel("PC2")
        # ax.set_zlabel("PC3")

        # рисуем ТОЛЬКО train
        if self._fold_counter % self.plot_every_n_folds == 0:



            # Create data with principal components

            if self.n_components == 3:
                Df = pd.DataFrame(data=X_viz,
                                           columns=axis_names)


            elif self.n_components == 2:
                Df = pd.DataFrame(data=X_viz,
                                           columns=axis_names[:2])

            # Установить параметр для вывода всех строк
            pd.set_option('display.max_rows', None)
            pd.set_option('display.max_columns', None)

            # Отображение данных на графике
            fig = plt.figure(figsize=(8, 8))
            if self.n_components==3:
                ax = fig.add_subplot(projection='3d')
            elif self.n_components==2:
                ax = fig.add_subplot()

            if language == "english":
                ax.set_xlabel(axis_names[0], fontsize=15)
                ax.set_ylabel(axis_names[1], fontsize=15)
                if self.n_components==3:
                    ax.set_zlabel(axis_names[2], fontsize=15)


                if self.visualizer_type == VisualizerType.PCA and self.with_reduction:
                    ax.set_title('{0}-component ({0}D) PCA. Train data'.format(self.n_components), fontsize=20)

                elif self.visualizer_type == VisualizerType.TSNE and self.with_reduction:
                    ax.set_title('{0}-component ({0}D) t-SNE. Train data'.format(self.n_components), fontsize=20)
                elif self.with_reduction == False:
                    ax.set_title('{0}-biomarker ({0}D). Train data'.format(self.n_components), fontsize=20)



            elif language == "ukrainian":
                ax.set_xlabel(axis_names_ukr[0], fontsize=15)
                ax.set_ylabel(axis_names_ukr[1], fontsize=15)
                if self.n_components == 3:
                    ax.set_zlabel(axis_names_ukr[2], fontsize=15)

                if self.visualizer_type == VisualizerType.PCA:
                    ax.set_title('{0}-компонентний ({0}D) МГК. Тренувальна вибірка'.format(self.n_components), fontsize=20)


                elif self.visualizer_type == VisualizerType.TSNE:
                    ax.set_title('{0}-компонентний ({0}D) t-SNE. Тренувальна вибірка'.format(self.n_components), fontsize=20)
                elif self.with_reduction == False:
                    ax.set_title('{0}-біомаркерна ({0}D). Тренувальна вибірка'.format(self.n_components), fontsize=20)


            labels = None
            #- labels = labels from classified class
            if membership_matrix is None:

                    #Classification with only one class


                # target = pd.data(data=np.array(['0']*len(self.train_ages.values)).transpose(), columns = ['Age category'])

                labels = np.array([0] * len(X))

            elif membership_matrix.ndim == 1:

                labels = membership_matrix

            elif membership_matrix.ndim == 2:


                labels = np.argmax(membership_matrix, axis=0)


            labels = np.array(labels) + 1       #  Transform labels list to np.array and numeration from 1
                                                # К каждому элементу массива прибавляется 1.
                                                # То есть, если у тебя были метки:
                                                # [0, 0, 1, 2]
                                                # после этой строки они станут:
                                                # [1, 1, 2, 3]





            """
            #finalDf.index = np.arange(1, len(finalDf) + 1)
            """

            """
            #targets = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
            #colors = ['r', 'g', 'b']
            """

            # Alphabeta of classes

            # targets = np.unique(labels)
            targets = set(labels)



            """
            #targets = [0, 1, 2, 3, 4]
            #colors = ['b', 'y','r','g','c']
            """

            """
            from matplotlib.colors import ListedColormap
        
            # Create an array of 256 colors for a custom colormap
            N = len(targets)
            # Example: a colormap from brown to white
            vals = np.ones((N, 4))
            vals[:, 0] = np.linspace(0.0, 0, N)  # R
            vals[:, 1] = np.linspace(0.0, 0, N)  # G
            vals[:, 2] = np.linspace(0.0, 0, N)  # B
            newcmp = ListedColormap(vals)
            base_colors = newcmp.colors
            print(base_colors)
            # Взять из палитры len(targets) цветов.
            # targets = np.unique(labels)
            """
            targets = set(labels)
            base_colors = np.array(plt.get_cmap('tab20', len(targets)).colors)  # Используем палитру 'tab10'
                                                                       # Берёт цветовую карту 'tab10' — это стандартная палитра из 10 ярких цветов.
                                                                       #
                                                                       # Второй аргумент (len(targets)) говорит Matplotlib:
                                                                       # «Мне нужно ровно столько цветов, сколько у меня кластеров/классов».
                                                                       #
                                                                       # То есть если у тебя, например, 3 кластера, будет создана палитра из 3 разных цветов.
                                                                       #
                                                                       # 2) .colors
                                                                       #
                                                                       # Извлекает массив RGB-цветов из палитры — список вида:
                                                                       #
                                                                       # [(0.1, 0.5, 0.9), (0.9, 0.3, 0.2), (0.2, 0.7, 0.3), ...]

            """
            #for class_ in targets:
            #    colors.append(wc.rgb_to_hex((int(255 * class_ / len (targets)), int(255 * class_ / len (targets)), int(255 * class_ / len (targets)))))
            """
            print(targets)





            if membership_matrix is not None:
                if membership_matrix.ndim == 2 and gradient:

                    membership = membership_matrix / membership_matrix.sum(axis=0)
                    membership = membership.T  # теперь форма (n_people, n_clusters)

                    person_colors = membership @ base_colors

                    if self.n_components == 3:
                        ax.scatter(
                            Df[axis_names[0]],
                            Df[axis_names[1]],
                            Df[axis_names[2]],
                            c=person_colors,
                            s=15,
                            alpha=0.8
                    )
                    elif self.n_components == 2:
                        ax.scatter(
                            Df[axis_names[0]],
                            Df[axis_names[1]],
                            c=person_colors,
                            s=15,
                            alpha=0.8)
                elif (membership_matrix.ndim == 2 or membership_matrix.ndim == 1) and (not gradient):
                    # Create target data with one column with labels and named 'Age category'
                    target = pd.DataFrame(data=labels, columns=['Age category'])

                    # Create data from concatenation of two along x axis
                    finalDf = pd.concat([Df, target], axis=1)

                    for target, color in zip(targets, base_colors):
                        # Select all indexes of humans with targeting classes

                        indicesToKeep = finalDf['Age category'] == target

                        if self.n_components == 3:
                            ax.scatter(finalDf.loc[indicesToKeep, axis_names[0]]
                                       , finalDf.loc[indicesToKeep, axis_names[1]]
                                       , finalDf.loc[indicesToKeep, axis_names[2]]
                                       , c=color
                                       , s=15
                                       , alpha=0.8)
                        elif self.n_components == 2:
                            ax.scatter(finalDf.loc[indicesToKeep, axis_names[0]]
                                       , finalDf.loc[indicesToKeep, axis_names[1]]
                                       , c=color
                                       , s=15
                                       , alpha=0.8)
            else:

                # Create target data with one column with labels and named 'Age category'
                target = pd.DataFrame(data=labels, columns=['Age category'])

                # Create data from concatenation of two along x axis
                finalDf = pd.concat([Df, target], axis=1)

                for target, color in zip(targets, base_colors):

                    # Select all indexes of humans with targeting classes

                    indicesToKeep = finalDf['Age category'] == target

                    if self.n_components == 3:
                        ax.scatter(finalDf.loc[indicesToKeep, axis_names[0]]
                                   , finalDf.loc[indicesToKeep, axis_names[1]]
                                   , finalDf.loc[indicesToKeep, axis_names[2]]
                                   , c=color
                                   , s=15
                                   , alpha=0.8)
                    elif self.n_components == 2:
                        ax.scatter(finalDf.loc[indicesToKeep, axis_names[0]]
                                   , finalDf.loc[indicesToKeep, axis_names[1]]
                                   , c=color
                                   , s=15
                                   , alpha=0.8)


            if (show_indexes):
                # Добавляем метки с номерами объектов рядом с точками
                for i in finalDf.index:                     # — это набор индексов выбранных объектов, которым ты хочешь подписать точки.

                    if self.n_components == 3:
                        ax.text(finalDf.loc[i, axis_names[0]] + 0.02,
                                # 0.02 чтобы текст не накладывался на точку
                                finalDf.loc[i, axis_names[1]] + 0.02,
                                finalDf.loc[i, axis_names[2]] + 0.02,
                                str(i),  # Здесь str(i) будет выводить номер объекта (индекс)
                                fontsize=9, color='black')
                    elif self.n_components == 2:
                        ax.text(finalDf.loc[i, axis_names[0]] + 0.02,
                                # 0.02 чтобы текст не накладывался на точку
                                finalDf.loc[i, axis_names[1]] + 0.02,
                                str(i),  # Здесь str(i) будет выводить номер объекта (индекс)
                                fontsize=9, color='black')


                    """2. Улучшить читаемость мелкого текста
        
                        Добавить контур (stroke) через path_effects:
                        
                        import matplotlib.patheffects as PathEffects
                        
                        txt = ax.text(
                            x, y, z, str(i),
                            fontsize=8, color='white'
                        )
                        txt.set_path_effects([PathEffects.withStroke(linewidth=2, foreground='black')])
                        
                        
                        Подписи будут выглядеть гораздо лучше.
                    """

            if y is not None:
                # Добавляем метки с возрастами объектов рядом с точками
                for i in finalDf.index:

                    if self.n_components == 3:
                        ax.text(finalDf.loc[i, axis_names[0]] + 0.05,
                                finalDf.loc[i, axis_names[1]] + 0.05,
                                finalDf.loc[i, axis_names[2]] + 0.05,
                                str(y[i]),  # Здесь str(i) будет выводить номер объекта (индекс)
                                fontsize=9, color='black')
                    elif self.n_components == 2:
                        ax.text(finalDf.loc[i, axis_names[0]] + 0.05,
                                finalDf.loc[i, axis_names[1]] + 0.05,
                                str(y[i]),  # Здесь str(i) будет выводить номер объекта (индекс)
                                fontsize=9, color='black')




                """
                # Mark the center of each fuzzy cluster
                if centers is not None:
        
                    for pt in centers:
                        pca_pt = self.pca(pt, 3)
                        ax.plot(pca_pt[0, 0], pca_pt[0, 1], pca_pt[0, 2], 'rs')
        
                """

            """
            for i, point in enumerate(features_set):
                # Определение цвета на основе принадлежности кластерам
                color = np.dot(u[i],
                               [[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # RGB на основе степеней принадлежности
                ax.plot(point[0], point[1], marker='o', markersize=5, color=color)
        
            # Отображение центров кластеров
            ax.scatter(centers[:, 0], centers[:, 1], marker='x', s=100, c='black', label='Кластерные центры')
            plt.legend()
            """

            #ominant_clusters = membership_matrix.argmax(axis=0)

            legend_elements = None
            if len(targets) > 1:

                if language=="english":
                    # Легенда по базовым кластерам
                    legend_elements = [
                        Line2D([0], [0], marker='o', color='w', label=f'Cluster {i + 1}',
                               markerfacecolor=base_colors[i], markersize=8)
                        for i in range(len(targets))
                    ]
                elif language=="ukrainian":
                    # Легенда по базовым кластерам
                    legend_elements = [
                        Line2D([0], [0], marker='o', color='w', label=f'Кластер {i + 1}',
                               markerfacecolor=base_colors[i], markersize=8)
                        for i in range(len(targets))
                    ]

            if legend_elements:
                ax.legend(handles=legend_elements)

            """
                  for j in range(classes_number):
        
                      # : (двоеточие) — означает, что мы берем все строки (или весь диапазон данных по первой оси).
                      plt.plot(data[:, 0][clusters == j], data[:, 1][clusters == j], 'o', label=f'cluster{j}')
        
                  plt.legend()
        
                  """

            # plt.scatter(self.data['MCH'], self.data['MCHC'], c=kmeans.labels_)
            # plt.show()

            # plt.scatter(self.data['MCH'], self.df_male['MCHC'], c=kmeans.labels_)
            # plt.show()

            ax.grid()

            ax.set_xlim([Df[axis_names[0]].min() -1, Df[axis_names[0]].max()+1])
            ax.set_ylim([Df[axis_names[1]].min()-1, Df[axis_names[1]].max()+1])

            if self.n_components == 3:
                ax.set_zlim([Df[axis_names[2]].min()-1, Df[axis_names[2]].max()+1])



            plt.tight_layout()
            plt.show()

        self._fold_counter += 1

        return X  # 🔑 НИЧЕГО НЕ МЕНЯЕМ




    def plot_mst(self, model, compare=False):
        """Compare - for two plots simultaneously"""
        X = model.X_fit_
        # Применяем PCA для проекции в пространство трех главных компонент
        #pca = PCA(n_components=3)
        #X_viz = pca.fit_transform(X)

        language = self.language

        columns = []
        if self.visualizer_type == VisualizerType.PCA and self.with_reduction:
            X_viz = self.visualizer.transform(X)
            #print("PCA explained variance ratio (1st, " + ', '.join(sufixes) + "): ",
            #      self.visualizer.explained_variance_ratio_)


            if language == "english":
                axis_names = ['principal component 1', 'principal component 2',
                              'principal component 3']




            elif language == "ukrainian":
                axis_names = ['Головна компонента 1', 'Головна компонента 2',
                                  'Головна компонента 3']







        elif self.visualizer_type == VisualizerType.TSNE and self.with_reduction:
            X_viz = self.visualizer.fit_transform(X)
            #divergence = self.visualizer.kl_divergence_
            #print("t-sne divergence (1st, " + ', '.join(sufixes) + "): ", divergence)
            axis_names = ['t-SNE 1', 't-SNE 2', 't-SNE 3']
        elif not self.with_reduction:
            X_viz = X
            axis_names = self.columns_for_non_reduction



        # Создаем 3D-график

        if compare:
            fig = plt.figure(figsize=(16, 8))

            if self.n_components==3:
                ax1 = fig.add_subplot(121, projection='3d')
                ax2 = fig.add_subplot(122, projection='3d')
            elif self.n_components==2:
                ax1 = fig.add_subplot(121)
                ax2 = fig.add_subplot(122)


            # fig, ax = plt.subplots(1, 2, figsize=(16, 6), projection="3d", sharex=True, sharey=True)

            # for axi, full_graph, colors in zip([ax1, ax2], [True, False], ['lightblue', model.labels_]):

            for axi, full_graph, colors in zip([ax1, ax2], [True, False], ['blue', model.labels_]):
                # print(dir(model))

                self.plot_mst_subgraph(model, X_viz, axi, full_graph, colors, axes_names, language)

            plt.show()
        else:

            # ig, ax = plt.figure(figsize=(16, 8), projection)
            # ax1 = fig.add_subplot(121, projection='3d')
            # ax2 = fig.add_subplot(122, projection='3d')

            # fig, ax = plt.subplots(1, 2, figsize=(16, 6), projection="3d", sharex=True, sharey=True)

            # for axi, full_graph, colors in zip([ax1, ax2], [True, False], ['lightblue', model.labels_]):

            for figure, full_graph, colors in zip([1, 2], [True, False], ['blue', model.labels_]):
                # plt.figure(figure)
                fig = plt.figure(figsize=(16, 6))

                if self.n_components == 3:
                    ax = fig.add_subplot(111, projection='3d')

                elif self.n_components == 2:
                    ax = fig.add_subplot(111)

                self.plot_mst_subgraph(model, X_viz, ax, full_graph, colors, axis_names, language)
                plt.show()

    def generate_distinct_colors(self, n):
        hues = np.linspace(0, 1, n, endpoint=False)
        colors = [plt.cm.hsv(h) for h in hues]
        return colors



    def generate_colors_spatial(self, X, n_colors=1000, k_neighbors=10):
        n = len(X)

        # 1. Генерируем базовые цвета (HSV)
        hues = np.linspace(0, 1, n_colors, endpoint=False)
        base_colors = [plt.cm.hsv(h)[:3] for h in hues]
        random.shuffle(base_colors)

        # 2. Считаем расстояния
        dist_matrix = pairwise_distances(X)

        # 3. Для каждой точки — k ближайших соседей
        neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors + 1]

        assigned_colors = [None] * n

        for i in range(n):
            best_color = None
            best_score = -np.inf

            for color in base_colors[:200]:  # ограничиваем перебор (ускорение)
                score = 0

                for nb in neighbors[i]:
                    if assigned_colors[nb] is not None:
                        # расстояние между цветами (RGB)
                        c1 = np.array(color)
                        c2 = np.array(assigned_colors[nb])
                        color_dist = np.linalg.norm(c1 - c2)

                        # чем ближе точки — тем сильнее штраф
                        spatial_dist = dist_matrix[i, nb]
                        score += color_dist / (spatial_dist + 1e-5)

                if score > best_score:
                    best_score = score
                    best_color = color

            assigned_colors[i] = best_color

        return assigned_colors


    def plot_mst_subgraph(self, model, X_viz, ax, full_graph, colors, axis_names, language):
        # print(dir(model))
        #cmap = 'rainbow'

        if full_graph == True:
            # print(type(model.full_tree_))
            # print(model.full_tree_)
            tree = model.full_tree_
            coo = tree.tocoo()
            edges = list(zip(coo.row, coo.col))
        else:
            cluster_graph = model.cluster_graph_
            coo = cluster_graph.tocoo()
            edges = list(zip(coo.row, coo.col))

        # segments = model.get_graph_segments(full_graph=full_graph)
        # start_points_pca, end_points_pca = self.segments_from_features_space_to_principal_component_space(segments)
        # print(segments)
        # axi.plot(segments[0], segments[1], '-k', zorder=1, lw=1)
        # axi.scatter(X[:, 0], X[:, 1], c=colors, cmap=cmap, zorder=2)
        # axi.axis('tight')
        # Для каждого сегмента рисуем линию в пространстве PCA
        """
        # Проходим по всем сегментам и рисуем линии в 3D-пространстве PCA
        for i in range(len(start_points_pca)):
            x_start, y_start, z_start = start_points_pca[i]
            x_end, y_end, z_end = end_points_pca[i]

            # Рисуем ребро между начальной и конечной точкой сегмента
            axi.plot([x_start, x_end], [y_start, y_end], [z_start, z_end], 'k-',zorder=1, lw=1)
        """

        for i, j in edges:

            if self.n_components == 3:
                ax.plot(
                    X_viz[[i, j], 0],
                    X_viz[[i, j], 1],
                    X_viz[[i, j], 2],
                    'k-', zorder=1, lw=1
                )
            elif self.n_components == 2:
                ax.plot(
                    X_viz[[i, j], 0],
                    X_viz[[i, j], 1],
                    'k-', zorder=1, lw=1
                )

        if type(colors) != type("blue"):
            #colors_palette = distinctipy.get_colors(len(set(colors)))
            colors_palette = self.generate_distinct_colors(len(set(colors)))
            random.shuffle(colors_palette)
            #colors_palette = self.generate_colors_spatial(X_viz, len(set(colors)))
            colors_list = []
            for label in colors:
                colors_list.append(colors_palette[label])
        else:
            colors_list = colors



        # Рисуем точки
        if self.n_components == 3:
            scatter = ax.scatter(X_viz[:, 0], X_viz[:, 1], X_viz[:, 2], c=colors_list, zorder=2)

        elif self.n_components == 2:
            scatter = ax.scatter(X_viz[:, 0], X_viz[:, 1], c=colors_list, zorder=2)

        # Добавляем точки для визуализации вершин
        # ax.scatter(start_points_pca[:, 0], start_points_pca[:, 1], start_points_pca[:, 2], c='r', s=50)
        # ax.scatter(end_points_pca[:, 0],  end_points_pca[:, 1], end_points_pca[:, 2], c='b', s=50)

        if language == "english":


            if self.visualizer_type == VisualizerType.PCA and self.with_reduction:
                ax.set_title('Full MST {0}-component ({0}D) PCA. Train data'.format(self.n_components) if full_graph else 'Trimmed MST {0}-component ({0}D) PCA. Train data'.format(self.n_components), fontsize=20)

            elif self.visualizer_type == VisualizerType.TSNE and self.with_reduction:
                ax.set_title('Full MST {0}-component ({0}D) t-SNE. Train data'.format(self.n_components) if full_graph else 'Trimmed MST {0}-component ({0}D) t-SNE. Train data'.format(self.n_components), fontsize=20)

            elif self.with_reduction == False:
                ax.set_title('Full MST {0}-biomarker ({0}D). Train data'.format(self.n_components) if full_graph else 'Trimmed MST {0}-biomarker ({0}D). Train data'.format(self.n_components), fontsize=20)




        elif language == "ukrainian":

            if self.visualizer_type == VisualizerType.PCA:
                ax.set_title('Повне МОД {0}-компонентний ({0}D) МГК. Тренувальна вибірка'.format(self.n_components) if full_graph else 'Обрізане МОД {0}-компонентний ({0}D) МГК. Тренувальна вибірка'.format(self.n_components), fontsize=20)



            elif self.visualizer_type == VisualizerType.TSNE:
                ax.set_title('Повне МОД {0}-компонентний ({0}D) t-SNE. Тренувальна вибірка'.format(self.n_components) if full_graph else 'Обрізане МОД {0}-компонентний ({0}D) t-SNE. Тренувальна вибірка'.format(self.n_components), fontsize=20)


            elif self.with_reduction == False:
                ax.set_title('Повне МОД {0}-біомаркерна ({0}D). Тренувальна вибірка'.format(self.n_components) if full_graph else 'Обрізане МОД {0}-біомаркерна ({0}D). Тренувальна вибірка'.format(self.n_components), fontsize=20)



        # Настраиваем оси
        ax.set_xlabel(axis_names[0])
        ax.set_ylabel(axis_names[1])

        if self.n_components == 3:
            ax.set_zlabel(axis_names[2])



        # ax[0].set_title('Full Minimum Spanning Tree', size=16)
        # ax[1].set_title('Trimmed Minimum Spanning Tree', size=16);


def pca(features_set, n_components_=2):
    """ PCA

        input:
            - X - (features_set) data with features (biomarkers)
            - n_components - number of principal components
        output:
            principal components
    """

    # Principal component analisys for 3 components
    pca = PCA(n_components=n_components_)
    principalComponents = pca.fit_transform(features_set)

    sufixes = []

    if n_components_ == 2:
        sufixes.append("2nd")
    elif n_components_ == 3:
        sufixes.append("3rd")
    else:
        #Warning! Maybe components more than 3.
        raise Exception("Number of components must be 2 or 3!")

    print("PCA explained variance ratio (1st, " + ', '.join(sufixes) + "): ", pca.explained_variance_ratio_)

    return principalComponents



def plot_pca_cumulative(dataframe):
    # Principal component analisys for 3 components

    features = dataframe.columns
    pca = PCA(n_components=len(features))
    principalComponents = pca.fit_transform(dataframe)

    exp_var_pca = pca.explained_variance_ratio_
    print(exp_var_pca)
    #
    # Cumulative sum of eigenvalues; This will be used to create step plot
    # for visualizing the variance explained by each principal component.
    #
    cum_sum_eigenvalues = np.cumsum(exp_var_pca)

    plt.bar(range(1, len(exp_var_pca) + 1), exp_var_pca, alpha=0.5, align='center',
            label='Індивідуальна пояснена дисперсія')
    plt.step(range(1, len(cum_sum_eigenvalues) + 1), cum_sum_eigenvalues, where='mid',
             label='Кумулятивна пояснена дисперсія')
    plt.ylabel('Частка поясненої дисперсії')
    plt.xlabel('Індекс головної компоненти')
    plt.legend(loc='best')
    plt.tight_layout()
    plt.grid()
    plt.show()
