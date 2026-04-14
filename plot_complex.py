import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.base import BaseEstimator, TransformerMixin


class PCAVisualizer(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=3, plot_every_n_folds=1):
        self.n_components = n_components
        self.plot_every_n_folds = plot_every_n_folds
        self._fold_counter = 0

    def fit(self, X, y=None):
        """ PCA

                input:
                    - X - (features_set) data with features (biomarkers)
                    - n_components - number of principal components
                output:
                    principal components
            """
        # Principal component analisys for 3 components
        self.pca_ = PCA(n_components=self.n_components)
        self.pca_.fit(X)

        return self


    """
    def transform(self, X):
        X_pca = self.pca_.transform(X)

        # рисуем ТОЛЬКО train
        if self._fold_counter % self.plot_every_n_folds == 0:
            plt.figure(figsize=(6, 5))
            plt.scatter(X_pca[:, 0], X_pca[:, 1], s=10, alpha=0.7)
            plt.xlabel("PC1")
            plt.ylabel("PC2")
            plt.title("Train data in PCA space")
            plt.grid(True)
            plt.tight_layout()
            plt.show()

        self._fold_counter += 1

        return X  # 🔑 НИЧЕГО НЕ МЕНЯЕМ
    """



    def plot_pca(self, X, y=None, title="3 component PCA", membership_matrix=None, centers=None,  show_indexes=False,  gradient=True):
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

        X_pca = self.pca_.transform(X)

        sufixes = []

        if self.n_components == 2:
            sufixes.append("2nd")
        elif self.n_components == 3:
            sufixes.append("3rd")
        else:
            # Warning! Maybe components more than 3.
            raise Exception("Number of components must be 2 or 3!")

        print("PCA explained variance ratio (1st, " + ', '.join(sufixes) + "): ", self.pca_.explained_variance_ratio_)


        language = "ukrainian" #english

        # 5️⃣ 3D plot
        # fig = plt.figure(figsize=(7, 6))
        # ax = fig.add_subplot(111, projection="3d")

        # scatter = ax.scatter(
        #    X_pca[:, 0],
        #    X_pca[:, 1],
        #    X_pca[:, 2],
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
            principalDf = pd.DataFrame(data=X_pca,
                                       columns=['principal component 1', 'principal component 2', 'principal component 3'])



            # Установить параметр для вывода всех строк
            pd.set_option('display.max_rows', None)
            pd.set_option('display.max_columns', None)

            # Отображение данных на графике
            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(projection='3d')

            if language == "english":
                ax.set_xlabel('Principal Component 1', fontsize=15)
                ax.set_ylabel('Principal Component 2', fontsize=15)
                ax.set_zlabel('Principal Component 3', fontsize=15)
                ax.set_title(title, fontsize=20)

            elif language == "ukrainian":
                ax.set_xlabel('Головна компонента 1', fontsize=15)
                ax.set_ylabel('Головна компонента 2', fontsize=15)
                ax.set_zlabel('Головна компонента 3', fontsize=15)
                ax.set_title('3-компонентний МГК', fontsize=20)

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

            # Взять из палитры len(targets) цветов.
            base_colors = np.array(plt.get_cmap('tab10', len(targets)).colors)  # Используем палитру 'tab10'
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

                    ax.scatter(
                        principalDf['principal component 1'],
                        principalDf['principal component 2'],
                        principalDf['principal component 3'],
                        c=person_colors,
                        s=15,
                        alpha=0.8
                    )
                elif (membership_matrix.ndim == 2 or membership_matrix.ndim == 1) and (not gradient):
                    # Create target data with one column with labels and named 'Age category'
                    target = pd.DataFrame(data=labels, columns=['Age category'])

                    # Create data from concatenation of two along x axis
                    finalDf = pd.concat([principalDf, target], axis=1)

                    for target, color in zip(targets, base_colors):
                        # Select all indexes of humans with targeting classes

                        indicesToKeep = finalDf['Age category'] == target

                        ax.scatter(finalDf.loc[indicesToKeep, 'principal component 1']
                                   , finalDf.loc[indicesToKeep, 'principal component 2']
                                   , finalDf.loc[indicesToKeep, 'principal component 3']
                                   , c=color
                                   , s=15
                                   , alpha=0.8)
            else:

                # Create target data with one column with labels and named 'Age category'
                target = pd.DataFrame(data=labels, columns=['Age category'])

                # Create data from concatenation of two along x axis
                finalDf = pd.concat([principalDf, target], axis=1)

                for target, color in zip(targets, base_colors):

                    # Select all indexes of humans with targeting classes

                    indicesToKeep = finalDf['Age category'] == target

                    ax.scatter(finalDf.loc[indicesToKeep, 'principal component 1']
                               , finalDf.loc[indicesToKeep, 'principal component 2']
                               , finalDf.loc[indicesToKeep, 'principal component 3']
                               , c=color
                               , s=15
                               , alpha=0.8)

            if (show_indexes):
                # Добавляем метки с номерами объектов рядом с точками
                for i in finalDf.index:                     # — это набор индексов выбранных объектов, которым ты хочешь подписать точки.
                    ax.text(finalDf.loc[i, 'principal component 1'] + 0.02, #0.02 чтобы текст не накладывался на точку
                            finalDf.loc[i, 'principal component 2'] + 0.02,
                            finalDf.loc[i, 'principal component 3'] + 0.02,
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
                     ax.text(finalDf.loc[i, 'principal component 1']+ 0.05,
                            finalDf.loc[i, 'principal component 2']+ 0.05,
                            finalDf.loc[i, 'principal component 3']+ 0.05,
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

            ax.set_xlim([principalDf['principal component 1'].min(), principalDf['principal component 1'].max()])
            ax.set_ylim([principalDf['principal component 2'].min(), principalDf['principal component 2'].max()])
            ax.set_zlim([principalDf['principal component 3'].min(), principalDf['principal component 3'].max()])

            plt.tight_layout()
            plt.show()

        self._fold_counter += 1

        return X  # 🔑 НИЧЕГО НЕ МЕНЯЕМ


    def plot_mst_pca(self, model, compare=False):
        X = model.X_fit_
        # Применяем PCA для проекции в пространство трех главных компонент
        #pca = PCA(n_components=3)
        #X_pca = pca.fit_transform(X)

        X_pca = self.pca_.transform(X)

        # Создаем 3D-график

        if compare:
            fig = plt.figure(figsize=(16, 8))
            ax1 = fig.add_subplot(121, projection='3d')
            ax2 = fig.add_subplot(122, projection='3d')

            # fig, ax = plt.subplots(1, 2, figsize=(16, 6), projection="3d", sharex=True, sharey=True)

            # for axi, full_graph, colors in zip([ax1, ax2], [True, False], ['lightblue', model.labels_]):

            for axi, full_graph, colors in zip([ax1, ax2], [True, False], ['blue', model.labels_]):
                # print(dir(model))

                self.plot_mst_subgraph(model, X_pca, axi, full_graph, colors)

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
                ax = fig.add_subplot(111, projection='3d')

                self.plot_mst_subgraph(model, X_pca, ax, full_graph, colors)
                plt.show()



    def plot_mst_subgraph(self, model, X_pca, ax, full_graph, colors):
        # print(dir(model))
        cmap = 'rainbow'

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
            ax.plot(
                X_pca[[i, j], 0],
                X_pca[[i, j], 1],
                X_pca[[i, j], 2],
                'k-', zorder=1, lw=1
            )

        # Рисуем точки
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=colors, cmap=cmap, zorder=2)
        # Добавляем точки для визуализации вершин
        # ax.scatter(start_points_pca[:, 0], start_points_pca[:, 1], start_points_pca[:, 2], c='r', s=50)
        # ax.scatter(end_points_pca[:, 0],  end_points_pca[:, 1], end_points_pca[:, 2], c='b', s=50)

        ax.set_title('Full MST' if full_graph else 'Trimmed MST', size=16)
        # Настраиваем оси
        ax.set_xlabel('PCA Component 1')
        ax.set_ylabel('PCA Component 2')
        ax.set_zlabel('PCA Component 3')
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
