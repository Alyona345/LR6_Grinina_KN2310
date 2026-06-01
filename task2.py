# БЛОК ПОДКЛЮЧЕНИЯ БИБЛИОТЕК

import numpy as np                   # Генерация случайных данных
import pandas as pd                  # Работа с таблицами
from sklearn.cluster import KMeans   # Алгоритм кластеризации K-Means
from sklearn.preprocessing import StandardScaler  # Масштабирование признаков
from collections import Counter      # Подсчёт элементов по кластерам
import matplotlib.pyplot as plt      # Построение графиков
from mpl_toolkits.mplot3d import Axes3D  # 3D-визуализация


# БЛОК ГЕНЕРАЦИИ И ПОДГОТОВКИ ДАННЫХ

np.random.seed(0)  # Фиксируем случайность для воспроизводимости
n = 200            # Количество записей

param1 = np.random.uniform(0, 1, n)        # Первый параметр: равномерно в [0; 1]
param2 = np.random.uniform(-2, 2, n)       # Второй параметр: равномерно в [-2; 2]
param3 = np.random.choice([0, 1], size=n)  # Третий параметр: 0 = "нет", 1 = "да"

# Собираем в DataFrame
df = pd.DataFrame({
    'param1': param1,
    'param2': param2,
    'param3': param3
})

print("Первые 5 строк датасета:")
print(df.head())
print(f"\nРаспределение param3: {dict(Counter(param3))} (0=нет, 1=да)")


# БЛОК МАСШТАБИРОВАНИЯ ПРИЗНАКОВ

# Масштабируем, чтобы диапазоны param1 [0;1] и param2 [-2;2] не влияли на результат
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)  # Все три признака приводим к единому масштабу


# БЛОК ПОДБОРА ЧИСЛА КЛАСТЕРОВ МЕТОДОМ ЛОКТЯ

inertias = []
k_range = range(1, 11)  # Проверяем k от 1 до 10

for k in k_range:
    model = KMeans(n_clusters=k, n_init=10, random_state=0)
    model.fit(df_scaled)
    inertias.append(model.inertia_)  # Суммарное расстояние до центроидов

plt.figure(figsize=(8, 4))
plt.plot(k_range, inertias, marker='o')
plt.xlabel('Количество кластеров (k)')
plt.ylabel('Inertia')
plt.title('Метод локтя')
plt.tight_layout()
plt.savefig("elbow2.png")  # Сохраняем график метода локтя
plt.close()
print("\nГрафик метода локтя сохранён: elbow2.png")


# БЛОК ОБУЧЕНИЯ МОДЕЛИ И ВЫВОДА РЕЗУЛЬТАТОВ

kmeans = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=0)
kmeans.fit(df_scaled)  # Обучаем на масштабированных данных

df['cluster'] = kmeans.labels_  # Добавляем метку кластера в исходный DataFrame

print("\nМетки кластеров:")
print(kmeans.labels_)

print("\nЦентры кластеров (в исходном масштабе):")
centers_original = scaler.inverse_transform(kmeans.cluster_centers_)  # Обратное масштабирование
centers_df = pd.DataFrame(centers_original, columns=['param1', 'param2', 'param3'])
print(centers_df.round(3))

print(f"\nInertia (качество): {kmeans.inertia_:.2f}")
print(f"Итераций до сходимости: {kmeans.n_iter_}")


# БЛОК ПОДСЧЁТА КОЛИЧЕСТВА ЭЛЕМЕНТОВ В КЛАСТЕРАХ

print("\nКоличество записей в каждом кластере:")
print(Counter(kmeans.labels_))


# БЛОК ВИЗУАЛИЗАЦИИ — 3D ГРАФИК

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')  # Создаём 3D-оси

colors = ['#2E86C1', '#E74C3C', '#27AE60']   # Цвет для каждого кластера
cluster_labels = [f'Кластер {i}' for i in range(3)]

for i in range(3):
    mask = df['cluster'] == i  # Выбираем точки текущего кластера
    ax.scatter(
        df.loc[mask, 'param1'],   # Ось X — param1 [0; 1]
        df.loc[mask, 'param2'],   # Ось Y — param2 [-2; 2]
        df.loc[mask, 'param3'],   # Ось Z — param3 (0=нет, 1=да)
        c=colors[i], label=cluster_labels[i], s=40, alpha=0.7
    )

# Наносим центроиды кластеров
ax.scatter(
    centers_original[:, 0],   # X-координаты центроидов
    centers_original[:, 1],   # Y-координаты центроидов
    centers_original[:, 2],   # Z-координаты центроидов
    marker='X', c='black', s=150, label='Центроиды', zorder=5
)

ax.set_xlabel('param1 [0; 1]')
ax.set_ylabel('param2 [-2; 2]')
ax.set_zlabel('param3 (0=нет, 1=да)')
ax.set_title('Кластеризация K-Means (3 признака)')
ax.legend()

plt.tight_layout()
plt.savefig("cluster2.png", dpi=150)  # Сохраняем 3D-график
plt.close()
print("3D-график кластеров сохранён: cluster2.png")
