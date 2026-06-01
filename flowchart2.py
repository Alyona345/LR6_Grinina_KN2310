import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

fig, ax = plt.subplots(figsize=(11, 28))
ax.set_xlim(0, 11)
ax.set_ylim(0, 28)
ax.axis('off')
fig.patch.set_facecolor('white')

# ─── Примитивы по ГОСТ 19.701 ────────────────────────────────────────────────

def terminator(ax, x, y, w, h, text):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.18",
                         linewidth=1.8, edgecolor='black', facecolor='#D6EAF8')
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold')

def process(ax, x, y, w, h, text):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="square,pad=0",
                         linewidth=1.5, edgecolor='black', facecolor='#FDFEFE')
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=8.5,
            multialignment='center')

def io_block(ax, x, y, w, h, text):
    dx = 0.35
    xs = [x-w/2+dx, x+w/2+dx, x+w/2-dx, x-w/2-dx]
    ys = [y-h/2,    y-h/2,    y+h/2,    y+h/2]
    poly = plt.Polygon(list(zip(xs, ys)), closed=True,
                       linewidth=1.5, edgecolor='black', facecolor='#EAFAF1')
    ax.add_patch(poly)
    ax.text(x, y, text, ha='center', va='center', fontsize=8.5,
            multialignment='center')

def decision(ax, x, y, w, h, text):
    xs = [x,     x+w/2, x,     x-w/2]
    ys = [y+h/2, y,     y-h/2, y]
    poly = plt.Polygon(list(zip(xs, ys)), closed=True,
                       linewidth=1.5, edgecolor='black', facecolor='#FEF9E7')
    ax.add_patch(poly)
    ax.text(x, y, text, ha='center', va='center', fontsize=8.5,
            multialignment='center')

def predefined(ax, x, y, w, h, text):
    """Предопределённый процесс — прямоугольник с двойными вертикальными линиями"""
    box = FancyBboxPatch((x-w/2, y-h/2), w, h,
                         boxstyle="square,pad=0",
                         linewidth=1.5, edgecolor='black', facecolor='#F5EEF8')
    ax.add_patch(box)
    lw = 0.25
    for sign in [-1, 1]:
        ax.plot([x + sign*(w/2 - lw), x + sign*(w/2 - lw)],
                [y - h/2, y + h/2], color='black', lw=1.2)
    ax.text(x, y, text, ha='center', va='center', fontsize=8.5,
            multialignment='center')

def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

def lbl(ax, x, y, text):
    ax.text(x, y, text, ha='center', va='center', fontsize=8, color='#444444')

# ─── Позиции блоков ───────────────────────────────────────────────────────────

W, H = 5.2, 0.72
cx = 5.5

Y = {
    'start':    27.0,
    'input':    25.5,
    'df':       24.0,
    'scale':    22.5,
    'loop':     21.0,   # ромб «k < 11?»
    'fit_k':    19.5,
    'next_k':   18.0,
    'save_elb': 16.5,
    'train':    15.0,
    'converge': 13.3,   # ромб «сошлась?»
    'labels':   11.6,
    'output':   10.1,
    'counter':   8.6,
    'plot3d':    7.1,
    'save':      5.6,
    'end':       4.1,
}

# ─── Рисуем блоки ─────────────────────────────────────────────────────────────

terminator (ax, cx, Y['start'],    W, H,   'НАЧАЛО')
io_block   (ax, cx, Y['input'],    W, H,   'ВВОД: n=200, random_state=0\nparam1∈[0;1], param2∈[-2;2], param3∈{0,1}')
process    (ax, cx, Y['df'],       W, H,   'Создание DataFrame\ndf = pd.DataFrame({param1, param2, param3})')
predefined (ax, cx, Y['scale'],    W, H,   'Масштабирование признаков\nStandardScaler → df_scaled')
decision   (ax, cx, Y['loop'],     W+0.4, 1.1, 'k ≤ 10?')
predefined (ax, cx, Y['fit_k'],    W, H,   'KMeans(n_clusters=k).fit(df_scaled)\nСохраняем inertia[k]')
process    (ax, cx, Y['next_k'],   W, H,   'k = k + 1')
process    (ax, cx, Y['save_elb'], W, H,   'Построение графика метода локтя\nСохранение: elbow2.png')
predefined (ax, cx, Y['train'],    W, H,   'Обучение KMeans(n_clusters=3, init="k-means++")\nна df_scaled')
decision   (ax, cx, Y['converge'], W+0.4, 1.1, 'Центроиды\nизменились?')
process    (ax, cx, Y['labels'],   W, H,   'df["cluster"] = kmeans.labels_\nОбратное масштабирование центроидов')
io_block   (ax, cx, Y['output'],   W, H,   'ВЫВОД: labels_, cluster_centers_\ninertia_, n_iter_')
process    (ax, cx, Y['counter'],  W, H,   'Подсчёт записей в кластерах\nCounter(kmeans.labels_)')
process    (ax, cx, Y['plot3d'],   W, H,   'Построение 3D scatter-plot\n(param1, param2, param3) + центроиды')
process    (ax, cx, Y['save'],     W, H,   'Сохранение графика\ncluster2.png')
terminator (ax, cx, Y['end'],      W, H,   'КОНЕЦ')

# ─── Стрелки: прямой поток ────────────────────────────────────────────────────

straight = ['start','input','df','scale']
for i in range(len(straight)-1):
    arrow(ax, cx, Y[straight[i]]-H/2, cx, Y[straight[i+1]]+H/2)

# scale → ромб loop
arrow(ax, cx, Y['scale']-H/2, cx, Y['loop']+0.55)

# ромб loop → ДА (вниз) → fit_k
arrow(ax, cx, Y['loop']-0.55, cx, Y['fit_k']+H/2)
lbl(ax, cx+0.4, Y['loop']-0.7, 'ДА')

# fit_k → next_k
arrow(ax, cx, Y['fit_k']-H/2, cx, Y['next_k']+H/2)

# next_k — петля назад к ромбу loop (слева)
loop_x = cx - W/2 - 1.0
ax.plot([cx - W/2, loop_x], [Y['next_k'], Y['next_k']], color='black', lw=1.5)
ax.plot([loop_x, loop_x],   [Y['next_k'], Y['loop']],   color='black', lw=1.5)
ax.annotate('', xy=(cx-(W+0.4)/2, Y['loop']),
            xytext=(loop_x, Y['loop']),
            arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

# ромб loop → НЕТ (вправо) → save_elbow
nyet_x = cx + (W+0.4)/2
ax.plot([nyet_x, nyet_x+1.2], [Y['loop'], Y['loop']],       color='black', lw=1.5)
ax.plot([nyet_x+1.2, nyet_x+1.2], [Y['loop'], Y['save_elb']], color='black', lw=1.5)
ax.annotate('', xy=(cx+W/2, Y['save_elb']),
            xytext=(nyet_x+1.2, Y['save_elb']),
            arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
lbl(ax, nyet_x+0.65, Y['loop']+0.15, 'НЕТ')

# save_elb → train
arrow(ax, cx, Y['save_elb']-H/2, cx, Y['train']+H/2)

# train → ромб converge
arrow(ax, cx, Y['train']-H/2, cx, Y['converge']+0.55)

# ромб converge → НЕТ (вниз) → labels
arrow(ax, cx, Y['converge']-0.55, cx, Y['labels']+H/2)
lbl(ax, cx+0.4, Y['converge']-0.7, 'НЕТ')

# ромб converge → ДА — петля назад к train (справа)
loop2_x = cx + W/2 + 1.1
ax.plot([cx+(W+0.4)/2, loop2_x], [Y['converge'], Y['converge']], color='black', lw=1.5)
ax.plot([loop2_x, loop2_x],      [Y['converge'], Y['train']],    color='black', lw=1.5)
ax.annotate('', xy=(cx+W/2, Y['train']),
            xytext=(loop2_x, Y['train']),
            arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
lbl(ax, loop2_x+0.4, Y['converge'], 'ДА')

# прямой поток вниз
for a, b in [('labels','output'),('output','counter'),
             ('counter','plot3d'),('plot3d','save'),('save','end')]:
    arrow(ax, cx, Y[a]-H/2, cx, Y[b]+H/2)

# ─── Легенда символов ГОСТ ────────────────────────────────────────────────────

lx, ly, lw2, lh2 = 0.4, 3.0, 1.6, 0.45
legend_items = [
    ('#D6EAF8', 'Терминатор (начало/конец)'),
    ('#FDFEFE', 'Процесс'),
    ('#EAFAF1', 'Ввод / Вывод'),
    ('#FEF9E7', 'Решение (условие)'),
    ('#F5EEF8', 'Предопределённый процесс'),
]
ax.text(lx, ly+0.6, 'Условные обозначения (ГОСТ 19.701):', fontsize=8, fontweight='bold')
for i, (color, desc) in enumerate(legend_items):
    y0 = ly - i * 0.55
    box = FancyBboxPatch((lx, y0-lh2/2), lw2, lh2,
                         boxstyle="square,pad=0",
                         linewidth=1.2, edgecolor='black', facecolor=color)
    ax.add_patch(box)
    ax.text(lx + lw2 + 0.15, y0, desc, va='center', fontsize=7.5)

# ─── Заголовок ────────────────────────────────────────────────────────────────

ax.text(cx, 27.75,
        'Алгоритм микросервиса кластеризации K-Means (main2.py)\nГОСТ 19.701–90',
        ha='center', va='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('flowchart2.png', dpi=150, bbox_inches='tight', facecolor='white')
print("Блок-схема сохранена: flowchart2.png")
