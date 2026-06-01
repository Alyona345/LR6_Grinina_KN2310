# ─── Блок 1: Простой пример построения графика ───────────────────────────────

import matplotlib.pyplot as plt

fig, ax = plt.subplots()          # Создаём фигуру и оси
ax.plot([1, 2, 3, 4], [1, 4, 2, 5])  # Рисуем линейный график по точкам
plt.ylabel('some numbers')        # Подпись оси Y
plt.tight_layout()                # Автоматически подбираем отступы
plt.savefig("diagram.png")        # Сохраняем график в файл


# ─── Блок 2: Подключение библиотек и генерация данных ────────────────────────

from sklearn.datasets import make_blobs  # Генерация синтетических кластеров
from sklearn.cluster import KMeans       # Алгоритм кластеризации K-Means
from collections import Counter          # Подсчёт количества элементов
import seaborn as sns                    # Визуализация данных
import matplotlib.pyplot as plt          # Построение графиков
import pandas as pd                      # Работа с таблицами данных

# Генерируем 200 точек, 2 признака, 4 кластера, разброс 0.5
dataset, classes = make_blobs(n_samples=200, n_features=2, centers=4, cluster_std=0.5, random_state=0)

# Оборачиваем массив в DataFrame для удобной работы
df = pd.DataFrame(dataset, columns=['var1', 'var2'])
print(df.head(2))  # Выводим первые 2 строки для проверки


# ─── Блок 3: Обучение модели K-Means ─────────────────────────────────────────

# Создаём модель: 4 кластера, инициализация k-means++, фиксированный random_state
kmeans = KMeans(n_clusters=4, init='k-means++', random_state=0).fit(df)

print(kmeans.labels_)           # Метка кластера для каждой точки
print(kmeans.cluster_centers_)  # Координаты центроидов кластеров
print(kmeans.inertia_)          # Сумма квадратов расстояний до центроидов (качество)
print(kmeans.n_iter_)           # Количество итераций до сходимости


# ─── Блок 4: Анализ распределения по кластерам ───────────────────────────────

# Считаем, сколько точек попало в каждый кластер
print(Counter(kmeans.labels_))


# ─── Блок 5: Визуализация кластеров ──────────────────────────────────────────

# Рисуем scatter-plot: цвет точки = номер кластера
sns.scatterplot(data=df, x='var1', y='var2', hue=kmeans.labels_)

plt.tight_layout()
plt.savefig("cluster.png")  # Сохраняем график без центроидов

# Добавляем центроиды поверх графика (красные крестики)
plt.scatter(
    kmeans.cluster_centers_[:, 0],  # X-координаты центроидов
    kmeans.cluster_centers_[:, 1],  # Y-координаты центроидов
    marker="X",                      # Форма маркера — крестик
    c="r",                           # Красный цвет
    s=80,                            # Размер маркера
    label="centroids"                # Метка для легенды
)
plt.legend()
plt.savefig("cluster.png")  # Перезаписываем файл с центроидами
