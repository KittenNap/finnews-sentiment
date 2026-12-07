"""Скорость обучения базовой сети как функция её топологии.

Обозначения: V - размер словаря, d - размер вектора слова, H - число
нейронов скрытого слоя, L - число скрытых слоёв, K = 3 - число классов,
n_max - длина дополненного предложения, B - размер пакета, N - размер
обучающей выборки.

Время эпохи складывается из S = ceil(N / B) шагов; шаг - это прямой и
обратный проход пакета и обновление весов оптимизатором Adam:

    t_epoch = S * (c0 + c1 * B * F + c2 * P + c3 * B * n_max * d),

где F - число операций полносвязных слоёв на одно предложение (прямой
и обратный проход ему пропорциональны), P - число параметров (Adam
обновляет каждый параметр на каждом шаге, включая всю таблицу векторов
слов: её градиент в PyTorch плотный), B * n_max * d - объём векторов слов
пакета, которые выбираются из таблицы и усредняются, c0 - постоянные
накладные расходы шага. Слагаемое c3 отделено от c1, потому что выборка
векторов упирается в память: одна её операция в десятки раз дороже
операции умножения матриц. Коэффициенты зависят от компьютера и находятся
по замерам методом наименьших квадратов.
"""
import math
import time

import numpy as np
import torch
from scipy.optimize import nnls

from finnews.training import make_loss, set_seed


def parameter_count(vocabulary_size, embedding_dim, hidden_size,
                    hidden_layers, num_classes=3):
    """Число параметров базовой сети по формуле:
    P = V d + [d H + H + (L - 1)(H^2 + H)] + (H K + K),
    при L = 0 выходной слой берёт вектор размера d."""
    embedding = vocabulary_size * embedding_dim
    if hidden_layers == 0:
        return embedding + embedding_dim * num_classes + num_classes
    hidden = (embedding_dim * hidden_size + hidden_size
              + (hidden_layers - 1) * (hidden_size ** 2 + hidden_size))
    output = hidden_size * num_classes + num_classes
    return embedding + hidden + output


def dense_operations(embedding_dim, hidden_size, hidden_layers,
                     num_classes=3):
    """Число арифметических операций полносвязных слоёв в прямом проходе
    одного предложения: слой - 2 * вход * выход (умножение и сложение)
    плюс по операции на функцию активации каждого скрытого нейрона."""
    if hidden_layers == 0:
        return 2 * embedding_dim * num_classes
    dense = (2 * embedding_dim * hidden_size
             + (hidden_layers - 1) * 2 * hidden_size ** 2
             + 2 * hidden_size * num_classes)
    return dense + hidden_layers * hidden_size


def measure_epoch(model, inputs, targets, batch_size=32, epochs=5,
                  learning_rate=1e-3, seed=0):
    """Замеряет время эпохи обучения (без оценки качества) и его части.

    Из epochs эпох берётся самая быстрая: она меньше всего искажена
    посторонней нагрузкой на компьютер. Возвращает словарь: seconds - вся
    эпоха, forward / backward / update - прямой проход с расчётом потерь,
    обратный проход и шаг Adam.
    """
    set_seed(seed)
    loss_function = make_loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    clock = time.perf_counter
    measured = []
    for _epoch in range(epochs):
        order = torch.randperm(len(inputs))
        parts = {"forward": 0.0, "backward": 0.0, "update": 0.0}
        started = clock()
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad()
            batch_inputs, batch_targets = inputs[batch], targets[batch]
            before = clock()
            loss = loss_function(model(batch_inputs), batch_targets)
            after_forward = clock()
            loss.backward()
            after_backward = clock()
            optimizer.step()
            after_update = clock()
            parts["forward"] += after_forward - before
            parts["backward"] += after_backward - after_forward
            parts["update"] += after_update - after_backward
        measured.append({"seconds": clock() - started, **parts})
    return min(measured, key=lambda item: item["seconds"])


def design_row(samples, batch_size, operations, parameters, padded_length,
               embedding_dim):
    """Строка матрицы для подбора коэффициентов: время эпохи линейно
    по (c0, c1, c2, c3) с множителями (S, S B F, S P, S B n_max d)."""
    steps = math.ceil(samples / batch_size)
    return [steps, steps * batch_size * operations, steps * parameters,
            steps * batch_size * padded_length * embedding_dim]


def fit_time_model(rows, seconds):
    """Неотрицательный метод наименьших квадратов: c >= 0, так как каждое
    слагаемое - реальное время. Возвращает (c, R^2)."""
    design = np.asarray(rows, dtype=float)
    observed = np.asarray(seconds, dtype=float)
    scale = design.max(axis=0)  # нормировка столбцов для устойчивости
    scaled_coefficients, _residual = nnls(design / scale, observed)
    coefficients = scaled_coefficients / scale
    predicted = design @ coefficients
    total = ((observed - observed.mean()) ** 2).sum()
    r_squared = 1.0 - ((observed - predicted) ** 2).sum() / total
    return coefficients, float(r_squared)
