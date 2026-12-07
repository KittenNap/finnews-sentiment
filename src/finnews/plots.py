"""Графики для блокнотов и отчёта: единый стиль, подписи по-русски.

Цвета: тональность - полярная шкала (негатив красный, нейтраль серый,
позитив синий); две сравниваемые серии (обучение / проверка) - синий
и оранжевый; величины на тепловых картах - один синий тон от светлого
к тёмному. Палитра проверена на различимость при нарушениях цветового
зрения.
"""
import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MaxNLocator, ScalarFormatter
from sklearn.metrics import roc_auc_score, roc_curve

from finnews import LABEL_NAMES_RU

CLASS_COLORS = ("#e34948", "#898781", "#2a78d6")  # негатив, нейтраль, позитив
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#f4f8fd", "#b7d3f6", "#6da7ec", "#2a78d6", "#184f95",
                  "#0d366b"])
WIDTH_INCHES = 6.3  # 16 см - ширина текста отчёта

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def use_decimal_comma(figure):
    """Заменяет десятичную точку запятой в подписях осей, ячеек и легенд."""
    for axes in figure.axes:
        for axis in (axes.xaxis, axes.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(
                    lambda value, _position: f"{value:g}".replace(".", ",")
                    .replace("-", "−")))
        legend = axes.get_legend()
        for label in [*axes.texts, *(legend.get_texts() if legend else ())]:
            label.set_text(re.sub(r"(?<=\d)\.(?=\d)", ",",
                                  label.get_text()))


def save(figure, path):
    """Сохраняет рисунок в PNG (для отчёта) и возвращает его."""
    use_decimal_comma(figure)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path)
    return figure


def class_counts(counts_by_split, path=None):
    """Число предложений каждого класса в выборках: столбцы по классам."""
    splits = list(counts_by_split)
    figure, axes = plt.subplots(figsize=(WIDTH_INCHES, 2.6))
    width = 0.8 / 3
    positions = np.arange(len(splits))
    for number, (name, color) in enumerate(zip(LABEL_NAMES_RU,
                                               CLASS_COLORS)):
        values = [counts_by_split[split][number] for split in splits]
        bars = axes.bar(positions + (number - 1) * width, values,
                        width * 0.92, color=color, label=name)
        axes.bar_label(bars, padding=2, fontsize=8, color=SECONDARY_INK)
    axes.set_xticks(positions, splits)
    axes.set_ylabel("предложений")
    # легенда над графиком: внутри она закрывает самый высокий столбец
    axes.legend(ncols=3, loc="lower right", bbox_to_anchor=(1, 1))
    axes.grid(axis="x", visible=False)
    return save(figure, path)


def class_shares(table, ylabel, path=None):
    """Доли классов в каждой строке таблицы: полосы по 100 %, справа - число
    предложений (table: строки - группы предложений, столбцы - классы,
    значения - число предложений)."""
    figure, axes = plt.subplots(
        figsize=(WIDTH_INCHES, 0.3 * len(table) + 1.0))
    totals = table.sum(axis=1).to_numpy()
    positions = np.arange(len(table))[::-1]
    left = np.zeros(len(table))
    for number, (name, color) in enumerate(zip(LABEL_NAMES_RU,
                                               CLASS_COLORS)):
        values = 100 * table.iloc[:, number].to_numpy() / totals
        axes.barh(positions, values, left=left, color=color, label=name,
                  edgecolor="white", linewidth=1.0, height=0.72)
        for position, start, value in zip(positions, left, values):
            axes.text(start + value / 2, position, f"{value:.0f}",
                      ha="center", va="center", fontsize=8, color="white")
        left += values
    for position, total in zip(positions, totals):
        axes.text(101, position, f"{int(total)}", va="center", fontsize=8,
                  color=SECONDARY_INK)
    axes.set_yticks(positions, list(table.index))
    axes.set_xlim(0, 100)
    axes.set_xlabel("доля предложений, % (справа – число предложений)")
    axes.set_ylabel(ylabel)
    axes.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axes.grid(visible=False)
    return save(figure, path)


def length_histograms(lengths_by_class, path=None):
    """Распределение длины предложений (в токенах) по классам."""
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH_INCHES, 2.3),
                                sharey=True)
    bins = np.arange(0, 85, 4)
    for number, (name, color) in enumerate(zip(LABEL_NAMES_RU,
                                               CLASS_COLORS)):
        values = lengths_by_class[number]
        axes[number].hist(values, bins=bins, color=color,
                          edgecolor="white", linewidth=0.8,
                          weights=np.full(len(values), 100 / len(values)))
        axes[number].axvline(np.median(values), color=INK, linewidth=1.0,
                             linestyle="--")
        axes[number].set_title(f"{name}\nмедиана {np.median(values):.0f}",
                               fontsize=9, fontweight="normal")
        axes[number].set_xlabel("токенов")
    axes[0].set_ylabel("доля предложений, %")
    return save(figure, path)


def vocabulary_coverage(minimum_frequencies, sizes, coverages, path=None):
    """Размер словаря и покрытие проверочной выборки от порога частоты."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(WIDTH_INCHES, 2.4))
    left.plot(minimum_frequencies, sizes, marker="o", markersize=5,
              color=SERIES_COLORS[0])
    left.set_xlabel("минимальная частота слова")
    left.set_ylabel("размер словаря")
    right.plot(minimum_frequencies, np.asarray(coverages) * 100, marker="o",
               markersize=5, color=SERIES_COLORS[0])
    right.set_xlabel("минимальная частота слова")
    right.set_ylabel("покрытие проверки, %")
    for axes in (left, right):
        axes.set_xticks(minimum_frequencies)
    figure.tight_layout()
    return save(figure, path)


def class_words(tables, path=None):
    """Слова, сильнее всего связанные с классом: доля предложений класса
    среди содержащих слово (tables: {номер класса: DataFrame word/share})."""
    figure, axes = plt.subplots(1, len(tables), figsize=(WIDTH_INCHES, 3.0))
    for axes_item, (number, table) in zip(np.atleast_1d(axes),
                                          tables.items()):
        positions = np.arange(len(table))[::-1]
        axes_item.barh(positions, table["share"] * 100,
                       color=CLASS_COLORS[number], height=0.65)
        axes_item.set_yticks(positions, table["word"], fontsize=8)
        axes_item.set_title(LABEL_NAMES_RU[number], fontsize=9)
        axes_item.set_xlabel("доля предложений класса, %")
        axes_item.grid(axis="y", visible=False)
        axes_item.set_xlim(0, 100)
    figure.tight_layout()
    return save(figure, path)


def training_curves(history, path=None):
    """Потери, accuracy и macro-F1 по эпохам на обучающей и проверочной
    выборках; пунктир - эпоха, веса которой оставлены (минимум потерь на
    проверке). Метрика, которой нет в журнале, не рисуется."""
    epochs = [record["epoch"] for record in history]
    best = [record["epoch"] for record in history if record["best"]][-1]
    figure, panels = plt.subplots(1, 3, figsize=(WIDTH_INCHES, 2.3))
    for axes, key, label in zip(panels, ("loss", "accuracy", "macro_f1"),
                                ("функция потерь", "accuracy", "macro-F1")):
        for prefix, name, color in (("train", "обучение", SERIES_COLORS[0]),
                                    ("validation", "проверка",
                                     SERIES_COLORS[1])):
            if f"{prefix}_{key}" in history[0]:
                axes.plot(epochs, [record[f"{prefix}_{key}"]
                                   for record in history],
                          color=color, label=name)
        axes.axvline(best, color=SECONDARY_INK, linestyle="--",
                     linewidth=1.0)
        axes.set_title(label, fontsize=9, fontweight="normal")
        axes.set_xlabel("эпоха")
        axes.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    late = best > (epochs[0] + epochs[-1]) / 2
    panels[-1].text(best, panels[-1].get_ylim()[0], f" эпоха {best} ",
                    fontsize=8, color=SECONDARY_INK, va="bottom",
                    ha="right" if late else "left")
    figure.tight_layout()
    figure.legend(*panels[0].get_legend_handles_labels(), fontsize=8,
                  ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return save(figure, path)


def confusion(matrix, title=None, path=None):
    """Матрица ошибок: строки - истинный класс, столбцы - предсказанный;
    в ячейке число предложений и доля от истинного класса."""
    matrix = np.asarray(matrix)
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    figure, axes = plt.subplots(figsize=(3.6, 3.1))
    axes.imshow(shares, cmap=BLUE_RAMP, vmin=0, vmax=1)
    for row in range(3):
        for column in range(3):
            dark = shares[row, column] > 0.55
            axes.text(column, row,
                      f"{matrix[row, column]}\n{shares[row, column]:.0%}",
                      ha="center", va="center", fontsize=8,
                      color="white" if dark else INK)
    axes.set_xticks(range(3), LABEL_NAMES_RU, fontsize=8, rotation=20,
                    ha="right", rotation_mode="anchor")
    axes.set_yticks(range(3), LABEL_NAMES_RU, fontsize=8)
    axes.set_xlabel("предсказанный класс")
    axes.set_ylabel("истинный класс")
    axes.grid(False)
    for spine in axes.spines.values():
        spine.set_visible(False)
    if title:
        axes.set_title(title, fontsize=9)
    return save(figure, path)


def roc_curves(targets, probabilities, title=None, path=None):
    """ROC-кривые «класс против остальных» с площадью под кривой."""
    targets = np.asarray(targets)
    figure, axes = plt.subplots(figsize=(3.4, 3.0))
    for number, (name, color) in enumerate(zip(LABEL_NAMES_RU,
                                               CLASS_COLORS)):
        positive = targets == number
        false_rate, true_rate, _thresholds = roc_curve(
            positive, probabilities[:, number])
        area = roc_auc_score(positive, probabilities[:, number])
        axes.plot(false_rate, true_rate, color=color,
                  label=f"{name} (AUC {area:.3f})")
    axes.plot([0, 1], [0, 1], color=AXIS, linestyle=":", linewidth=1.0)
    axes.set_xlabel("доля ложных срабатываний")
    axes.set_ylabel("доля найденных")
    axes.set_aspect("equal")
    axes.legend(loc="lower right", fontsize=7.5)
    if title:
        axes.set_title(title, fontsize=9)
    return save(figure, path)


def projection(points, targets, predicted, explained, path=None):
    """Точки на плоскости двух главных компонент, цвет - истинный класс,
    крестик - предложение, класс которого сеть определила неверно.
    explained - доли дисперсии, объяснённые компонентами."""
    targets = np.asarray(targets)
    wrong = targets != np.asarray(predicted)
    figure, axes = plt.subplots(figsize=(4.4, 3.4))
    for number in (1, 2, 0):  # нейтральные снизу, негативные сверху
        right_ones = (targets == number) & ~wrong
        wrong_ones = (targets == number) & wrong
        axes.scatter(points[right_ones, 0], points[right_ones, 1], s=9,
                     color=CLASS_COLORS[number], label=LABEL_NAMES_RU[number],
                     alpha=0.75, linewidths=0.3, edgecolors="white")
        axes.scatter(points[wrong_ones, 0], points[wrong_ones, 1], s=16,
                     color=CLASS_COLORS[number], marker="x", linewidths=1.0)
    axes.scatter([], [], s=16, color=INK, marker="x", linewidths=1.0,
                 label="ошибка сети")
    axes.set_xlabel(f"1-я главная компонента ({explained[0]:.0%} дисперсии)")
    axes.set_ylabel(f"2-я главная компонента ({explained[1]:.0%})")
    axes.legend(loc="best", fontsize=7.5, markerscale=1.4)
    return save(figure, path)


def predicted_vs_measured(measured, predicted, groups, check, path=None):
    """Замеренное и рассчитанное по формуле время эпохи (точка на
    диагонали - точный прогноз); цвет - какой параметр менялся, ромбы -
    проверочные топологии (check: пара замеры, расчёт), которые в подборе
    коэффициентов не участвовали."""
    measured = np.asarray(measured)
    predicted = np.asarray(predicted)
    figure, axes = plt.subplots(figsize=(3.9, 3.4))
    for number, group in enumerate(dict.fromkeys(groups)):
        chosen = np.asarray(groups) == group
        axes.scatter(measured[chosen], predicted[chosen], s=22,
                     color=SERIES_COLORS[number % len(SERIES_COLORS)],
                     label=group, edgecolors="white", linewidths=0.6)
    check_measured, check_predicted = map(np.asarray, check)
    axes.scatter(check_measured, check_predicted, s=26, marker="D",
                 facecolors="none", edgecolors=INK, linewidths=1.0,
                 label="проверка")
    high = 1.08 * max(measured.max(), predicted.max(), check_measured.max(),
                      check_predicted.max())
    axes.plot([0, high], [0, high], color=AXIS, linestyle=":",
              linewidth=1.0)
    axes.set_xlim(0, high)
    axes.set_ylim(0, high)
    axes.set_xlabel("замер, с на эпоху")
    axes.set_ylabel("расчёт по формуле, с на эпоху")
    axes.legend(fontsize=7.5, loc="upper left")
    return save(figure, path)


def time_curves(series, ylabel, path=None):
    """Время эпохи от одного параметра топологии: замер (точки) и расчёт
    (линия). series: {подпись: (x, замер, расчёт)}."""
    figure, axes_list = plt.subplots(1, len(series),
                                     figsize=(WIDTH_INCHES, 2.3))
    for axes, (label, (values, measured, predicted)) in zip(
            np.atleast_1d(axes_list), series.items()):
        axes.plot(values, predicted, color=SERIES_COLORS[0], label="расчёт")
        axes.scatter(values, measured, s=18, color=SERIES_COLORS[1],
                     zorder=3, label="замер", edgecolors="white",
                     linewidths=0.6)
        axes.set_xlabel(label)
        axes.set_ylim(bottom=0)
    np.atleast_1d(axes_list)[0].set_ylabel(ylabel)
    np.atleast_1d(axes_list)[0].legend(fontsize=7.5)
    figure.tight_layout()
    return save(figure, path)


def side_by_side(paths, path):
    """Склеивает готовые PNG в один ряд (матрица ошибок + ROC)."""
    images = [plt.imread(str(item)) for item in paths]
    figure, axes = plt.subplots(1, len(images),
                                figsize=(WIDTH_INCHES, 3.0))
    for axes_item, image in zip(np.atleast_1d(axes), images):
        axes_item.imshow(image)
        axes_item.axis("off")
    figure.tight_layout()
    return save(figure, path)


def activations(path=None):
    """Графики передаточных функций нейронов."""
    import torch

    points = torch.linspace(-4, 4, 400)
    functions = {
        "ReLU: max(0, z)": torch.relu(points),
        "tanh(z)": torch.tanh(points),
        "GELU: z·Φ(z)": torch.nn.functional.gelu(points),
        "сигмоида: 1/(1 + e⁻ᶻ)": torch.sigmoid(points),
    }
    figure, axes = plt.subplots(1, 4, figsize=(WIDTH_INCHES, 1.9),
                                sharex=True)
    for axes_item, (name, values) in zip(axes, functions.items()):
        axes_item.plot(points, values, color=SERIES_COLORS[0])
        axes_item.set_title(name, fontsize=8, fontweight="normal")
        axes_item.axhline(0, color=AXIS, linewidth=0.8)
        axes_item.axvline(0, color=AXIS, linewidth=0.8)
        axes_item.set_xlabel("z")
    axes[0].set_ylabel("f(z)")
    figure.tight_layout()
    return save(figure, path)


def heatmap(values, row_labels, column_labels, title, axes,
            value_format=".3f"):
    """Тепловая карта значений метрики с подписями в ячейках."""
    values = np.asarray(values, dtype=float)
    low, high = np.nanmin(values), np.nanmax(values)
    axes.imshow(values, cmap=BLUE_RAMP, vmin=low, vmax=high, aspect="auto")
    middle = (low + high) / 2
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            if np.isnan(value):
                continue
            axes.text(column, row, format(value, value_format),
                      ha="center", va="center", fontsize=7.5,
                      color="white" if value > middle else INK)
    axes.set_xticks(range(len(column_labels)), column_labels, fontsize=8)
    axes.set_yticks(range(len(row_labels)), row_labels, fontsize=8)
    axes.set_title(title, fontsize=9)
    axes.grid(False)
    for spine in axes.spines.values():
        spine.set_visible(False)
    return axes


def metric_bars(names, means, deviations, xlabel, reference=None,
                reference_label=None, path=None, highlight=None):
    """Среднее значение метрики (точка) и разброс по повторам (отрезок
    ± стандартное отклонение). Не столбцы: ось начинается не с нуля."""
    figure, axes = plt.subplots(
        figsize=(WIDTH_INCHES, 0.32 * len(names) + 0.8))
    positions = np.arange(len(names))[::-1]
    colors = [SERIES_COLORS[1] if highlight and name in highlight
              else SERIES_COLORS[0] for name in names]
    axes.hlines(positions, np.asarray(means) - deviations,
                np.asarray(means) + deviations, color=colors, linewidth=1.6)
    axes.scatter(means, positions, color=colors, s=30, zorder=3)
    for position, mean in zip(positions, means):  # числа - справа столбцом
        axes.text(1.01, position, f"{mean:.3f}", va="center", fontsize=8,
                  color=SECONDARY_INK,
                  transform=axes.get_yaxis_transform())
    if reference is not None:
        axes.axvline(reference, color=CLASS_COLORS[0], linestyle="--",
                     linewidth=1.0)
        axes.text(reference, positions[0] + 0.55, f" {reference_label}",
                  fontsize=8, color=CLASS_COLORS[0], va="bottom")
    axes.set_yticks(positions, names)
    axes.set_xlabel(xlabel)
    axes.grid(axis="y", visible=False)
    low = min(np.asarray(means) - np.nan_to_num(deviations)) - 0.03
    axes.set_xlim(left=max(0.0, low))
    return save(figure, path)
