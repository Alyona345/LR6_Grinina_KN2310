import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import numpy as np

fig, ax = plt.subplots(figsize=(10, 22))
ax.set_xlim(0, 10)
ax.set_ylim(0, 22)
ax.axis('off')
fig.patch.set_facecolor('white')

# ─── Вспомогательные функции отрисовки фигур по ГОСТ 19.701 ──────────────────

def terminator(ax, x, y, w, h, text):
    """Терминатор (начало/конец) — скруглённый прямоугольник"""
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.15",
                         linewidth=1.5, edgecolor='black', facecolor='#D6EAF8')
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold')

def process(ax, x, y, w, h, text):
    """Процесс — прямоугольник"""
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="square,pad=0",
                         linewidth=1.5, edgecolor='black', facecolor='#FDFEFE')
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=9, wrap=True,
            multialignment='center')

def io_block(ax, x, y, w, h, text):
    """Ввод/Вывод — параллелограмм"""
    dx = 0.3
    xs = [x - w/2 + dx, x + w/2 + dx, x + w/2 - dx, x - w/2 - dx]
    ys = [y - h/2,       y - h/2,       y + h/2,       y + h/2]
    poly = plt.Polygon(list(zip(xs, ys)), closed=True,
                       linewidth=1.5, edgecolor='black', facecolor='#EAFAF1')
    ax.add_patch(poly)
    ax.text(x, y, text, ha='center', va='center', fontsize=9,
            multialignment='center')

def decision(ax, x, y, w, h, text):
    """Решение — ромб"""
    xs = [x,       x + w/2, x,       x - w/2]
    ys = [y + h/2, y,       y - h/2, y]
    poly = plt.Polygon(list(zip(xs, ys)), closed=True,
                       linewidth=1.5, edgecolor='black', facecolor='#FEF9E7')
    ax.add_patch(poly)
    ax.text(x, y, text, ha='center', va='center', fontsize=9,
            multialignment='center')

def arrow(ax, x1, y1, x2, y2):
    """Соединительная линия со стрелкой"""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

def label(ax, x, y, text, fontsize=8):
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color='#555555')

# ─── Координаты блоков (сверху вниз) ─────────────────────────────────────────

W, H = 4.5, 0.65   # ширина и высота стандартного блока
cx = 5              # центр по X

blocks = {
    'start':    21.0,
    'input':    19.6,
    'preproc':  18.2,
    'elbow':    16.8,
    'init':     15.4,
    'assign':   14.0,
    'recalc':   12.6,
    'converge': 11.0,   # ромб
    'output':    9.2,
    'visual':    7.8,
    'save':      6.4,
    'end':       5.0,
}

# ─── Отрисовка блоков ─────────────────────────────────────────────────────────

terminator(ax, cx, blocks['start'],  W, H, 'НАЧАЛО')
io_block  (ax, cx, blocks['input'],  W, H, 'ВВОД: генерация данных\nmake_blobs(n=200, centers=4)')
process   (ax, cx, blocks['preproc'],W, H, 'Создание DataFrame\ndf = pd.DataFrame(dataset)')
process   (ax, cx, blocks['elbow'],  W, H, 'Определение числа кластеров k\n(метод локтя / задано вручную: k=4)')
process   (ax, cx, blocks['init'],   W, H, 'Инициализация центроидов\nKMeans(init="k-means++")')
process   (ax, cx, blocks['assign'], W, H, 'Присвоение точек кластерам\n(минимальное расстояние до центроида)')
process   (ax, cx, blocks['recalc'],  W, H, 'Пересчёт центроидов\n(среднее арифметическое точек кластера)')
decision  (ax, cx, blocks['converge'], W+0.5, 1.1,
           'Центроиды\nизменились?')
io_block  (ax, cx, blocks['output'], W, H,
           'ВЫВОД: labels, cluster_centers_\ninertia_, n_iter_')
process   (ax, cx, blocks['visual'], W, H,
           'Визуализация кластеров\nsns.scatterplot() + plt.scatter()')
process   (ax, cx, blocks['save'],   W, H, 'Сохранение графика\nplt.savefig("cluster.png")')
terminator(ax, cx, blocks['end'],    W, H, 'КОНЕЦ')

# ─── Стрелки (основной поток) ─────────────────────────────────────────────────

sequence = ['start','input','preproc','elbow','init','assign','recalc']
for i in range(len(sequence) - 1):
    a, b = sequence[i], sequence[i+1]
    arrow(ax, cx, blocks[a] - H/2, cx, blocks[b] + H/2)

# стрелка к ромбу «решение»
arrow(ax, cx, blocks['recalc'] - H/2, cx, blocks['converge'] + 0.55)

# ДА — вниз к блоку вывода
arrow(ax, cx, blocks['converge'] - 0.55, cx, blocks['output'] + H/2)
label(ax, cx + 0.35, blocks['converge'] - 0.7, 'НЕТ')

# НЕТ → возврат к «Присвоение» (петля справа)
loop_x = cx + W/2 + 0.9
ax.annotate('', xy=(cx + W/2, blocks['assign']),
            xytext=(loop_x, blocks['assign']),
            arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
ax.plot([loop_x, loop_x],
        [blocks['assign'], blocks['converge']],
        color='black', lw=1.5)
ax.plot([cx + (W+0.5)/2, loop_x],
        [blocks['converge'], blocks['converge']],
        color='black', lw=1.5)
label(ax, loop_x + 0.45, blocks['converge'], 'ДА')

# основной поток вниз после решения
for a, b in [('output','visual'), ('visual','save'), ('save','end')]:
    arrow(ax, cx, blocks[a] - H/2, cx, blocks[b] + H/2)

# ─── Заголовок ────────────────────────────────────────────────────────────────

ax.text(cx, 21.75,
        'Алгоритм микросервиса кластеризации K-Means\n(ГОСТ 19.701–90)',
        ha='center', va='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('flowchart.png', dpi=150, bbox_inches='tight', facecolor='white')
print("Блок-схема сохранена: flowchart.png")
