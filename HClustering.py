import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist
from sklearn.preprocessing import MinMaxScaler
from sklearn.datasets import make_classification
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.cluster import AgglomerativeClustering
import cases as cs
import pre_processed_dataset_loader as ppdl

provider, version, type_, sex, age_lower, age_upper = cs.case_2()

#Fill empty
#fe.create_filled(provider, version, type_, sex, age_lower, age_upper)
dataframe_geront_gemogramma_male = ppdl.load_dataset(provider, version, type_, sex)

"""
df_male = pd.read_excel('datasets/gemogramma.xlsx',
                          sheet_name='male',
                          names=['Age',
                                 'MCH',
                                 'MCHC',
                                 'MCV',
                                 'MPV',
                                 'PDW',
                                 'RDW',
                                 'Hematocrit',
                                 'Hemoglobin',
                                 'Granulocytes',
                                 'Red blood cells',
                                 'Leukocytes',
                                 'Lymphocytes',
                                 'Monocyte',
                                 'Thrombocrit',
                                 'Thrombocytes',
                                 'ESR'])
"""
print('Data was imported')
"""
# Scatterplot of two parameters
plt.scatter(dataframe_geront_gemogramma_male['Hemoglobin'],
            dataframe_geront_gemogramma_male['Leukocytes'], color=(1,0,0))
plt.xlim(75, 180)
plt.ylim(0, 50)
plt.show()
"""


"""
fig = plt.figure(figsize=(12, 12))
ax = fig.add_subplot(projection='3d')

sequence_containing_x_vals = list(range(220, 400))
sequence_containing_y_vals = list(range(0, 180))
sequence_containing_z_vals = list(range(0, 1000))



ax.scatter(dataframe_geront_gemogramma_male['MCH'],dataframe_geront_gemogramma_male['MCHC'],dataframe_geront_gemogramma_male['MCV'])
plt.show()
"""
"""
print('------------INFO DATAFRAME MALE------------')
print('SIZE: ', df_male.size)
print('ROWS: ', df_male.shape[0])
print('ISNULL: ', df_male.isnull().sum().sum())

df_male = df_male.dropna(subset=['Age'])

df_male = df_male.drop(df_male[df_male['Age'] < 23].index)
df_male = df_male.drop(df_male[df_male['Age'] > 90].index)

df_male = df_male.dropna(thresh=8)

df_male = df_male.sort_values(by='Age')
df_male.interpolate(method='polynomial', order=2)       # !!!!!!!!!!!!!!
df_male = df_male.ffill()
df_male = df_male.bfill()
df_male = df_male.sort_index()
df_male = df_male.sample(frac=1).reset_index(drop=True)
df_male = df_male.reset_index(drop=True)

print('------------INFO DATAFRAME FEMALE (after)------------')
print('SIZE: ', df_male.size)
print('ROWS: ', df_male.shape[0])
print('ISNULL: ', df_male.isnull().sum().sum())

pd.set_option('display.max_rows', 10)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.colheader_justify', 'center')
pd.set_option('display.precision', 3)





# Шаг 1: Импорт данных
data = pd.read_excel('data.xlsx')

# Шаг 2: Предварительная обработка данных
# Если нужно, выполните нормализацию данных

# Шаг 3: Расчет матрицы расстояний
distance_matrix = pdist(data, metric='euclidean')

# Шаг 4: Агломеративная кластеризация
Z = linkage(distance_matrix, method='ward')

# Шаг 5: Построение дендрограммы
plt.figure(figsize=(10, 7))
dendrogram(Z)
plt.show()

# Шаг 6: Определение кластеров
max_d = 50  # Уровень среза дендрограммы
clusters = fcluster(Z, max_d, criterion='distance')

# Вывод кластеров
data['Cluster'] = clusters
print(data)

"""

# Шаг 1: Создание объекта MinMaxScaler
scaler = MinMaxScaler()

# Шаг 2: Применение нормализации к данным
df_normalized = pd.DataFrame(scaler.fit_transform(dataframe_geront_gemogramma_male), columns=dataframe_geront_gemogramma_male.columns)


distance_matrix_euclidean = pdist(df_normalized, metric='euclidean')
#distance_matrix_manhetten = pdist(df_normalized, metric='cityblock')
#distance_matrix_mahalonobis = pdist(df_normalized, metric='mahalanobis')

# Шаг 4: Агломеративная кластеризация
Z = linkage(distance_matrix_euclidean, method='ward')
#Z2 = linkage(distance_matrix_manhetten, method='ward')
# = linkage(distance_matrix_mahalonobis, method='ward')


# Шаг 5: Построение дендрограммы
plt.figure(figsize=(10, 7))
dendrogram(Z)

plt.show()



#plt.figure(figsize=(10, 7))
#dendrogram(Z2)
#plt.show()


#plt.figure(figsize=(10, 7))
#dendrogram(Z3)
#plt.show()

# Все вище була агломеративна кластеризація

#K = int(10)  # Clusters number
K = int(2)  # Clusters number
#ierarchical_cluster = AgglomerativeClustering(n_clusters=K, metric='euclidean', linkage='ward')
hierarchical_cluster = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average')

labels = hierarchical_cluster.fit_predict(df_normalized)

print(df_normalized.shape[0])

n = int(df_normalized.shape[0])

matrix = np.zeros((n, K), dtype=int)

# Convertin predicted output to matrix Zaichenko w_ij form
for label_index in range(len(labels)):
    matrix[label_index][labels[label_index]] = 1

print(matrix)
print(len(matrix))


def division_coefficient():
    result = 0

    for j in range(0, K):
        for i in range(0, n):
            result += (matrix[i][j] ** 2) / n

    return result


def crisp_index(div_coef):
    NFI = (K * div_coef - 1) / (K - 1)

    return NFI


def division_entropy():
    H = 0

    for j in range(0, K):
        for i in range(0, n):
            H += ((matrix[i][j] ** 2) * np.log(matrix[i][j])) / n

    H *= -1


dc = division_coefficient()
print("DIVISION COEFFICIENT: {0}", dc)
print("Crisp_index: {0}", crisp_index(dc))

print(labels)
# plt.scatter(df_male['MCH'], df_male['MCHC'], c=labels)
# plt.show()

fig = plt.figure(figsize=(12, 12))
ax = fig.add_subplot(projection='3d')

sequence_containing_x_vals = list(range(220, 400))
sequence_containing_y_vals = list(range(0, 180))
sequence_containing_z_vals = list(range(0, 1000))

import pca_complex as pc
pc.plot_pca(dataframe_geront_gemogramma_male, labels)
#ax.scatter(df_male['MCH'], df_male['MCHC'], df_male['MCV'], c=labels)
#plt.show()

# Результат
print(df_normalized)


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')



