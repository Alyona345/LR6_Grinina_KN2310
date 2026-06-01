#БЛОК ПОСТРОЕНИЯ ГРАФИКА diagram.png
# import matplotlib.pyplot as plt #Библиотека для построения графиков

# fig, ax = plt.subplots() #Создание фигуры и осей
# ax.plot([1, 2, 3, 4], [1, 4, 2, 5]) #Построение графика
# plt.ylabel('some numbers') #Подпись оси Y
# plt.tight_layout() #Автоматическое форматирование графика
# plt.savefig("diagram.png") #Сохранение графика в файл

# БЛОК ГЕНЕРАЦИИ И ПОДГОТОВКИ ДАННЫХ
from sklearn.datasets import make_blobs #Генерация кластеров
import pandas as pd #Библиотека для работы с таблицами
dataset, classes = make_blobs(n_samples=200, n_features=2, centers=4, cluster_std=0.5, random_state=0) #Генерация 200 точек в 2D пространстве с 4 центрами, стандартным отклонением 0.5 и случайным состоянием 0
df = pd.DataFrame(dataset, columns=['var1', 'var2']) #Оборачиваем в датафрейм
print(df.head(2)) #Вывод первых 2 строк

#БЛОК ПОДБОРА ЧИСЛА КЛАСТЕРОВ МЕТОДОМ ЛОКТЯ
from yellowbrick.cluster import KElbowVisualizer #Библиотека для визуализации кластеров
from sklearn.cluster import KMeans #Алгоритм кластеризации
model = KMeans() #Создание модели
# visualizer = KElbowVisualizer(model, k=(1,12)).fit(df) #Подбор оптимального количества кластеров
# visualizer.show() #Вывод графика

#БЛОК ОБУЧЕНИЯ МОДЕЛИ И ВЫВОДА РЕЗУЛЬТАТОВ
kmeans = KMeans(n_clusters=4, init='k-means++', random_state=0).fit(df) #Создание модели с 4 кластерами
print(kmeans.labels_) #Вывод меток кластеров
print(kmeans.cluster_centers_) #Вывод центров кластеров
print(kmeans.inertia_) #Суммарное расстояние от точек до центров кластеров
print(kmeans.n_iter_) #Количество итераций

#БЛОК ПОДСЧЁТА КОЛИЧЕСТВА ЭЛЕМЕНТОВ В КЛАСТЕРАХ
from collections import Counter #Инструмент для подсчёта количества элементов в списке
Counter(kmeans.labels_) #Подсчёт количества элементов в каждом кластере
print(Counter(kmeans.labels_)) #Вывод количества элементов в каждом кластере

import seaborn as sns #Библиотека для визуализации данных
import matplotlib.pyplot as plt #Библиотека для построения графиков

#БЛОК ВИЗУАЛИЗАЦИИ РЕЗУЛЬТАТОВ КЛАСТЕРИЗАЦИИ
sns.scatterplot(data=df, x='var1', y='var2', hue=kmeans.labels_) #Каждой точке соответствует цвет кластера
plt.tight_layout() #Автоматическое форматирование графика
plt.savefig("cluster.png") #Сохранение графика в файл
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],marker="X", c="r", s=80, label= "centroids") #Вывод центров кластеров
plt.legend() #Вывод легенды
plt.savefig("cluster.png") #Сохранение графика в файл

#Вариант 3