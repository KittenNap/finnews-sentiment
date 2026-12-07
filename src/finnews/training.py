"""Обучение сети мини-пакетами с ранней остановкой по проверочной выборке."""
import copy
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from finnews.evaluation import classification_metrics, predict_proba


@dataclass
class TrainingConfig:
    """Параметры обучения.

    epochs      - наибольшее число эпох (полных проходов по выборке);
    batch_size  - размер мини-пакета, по которому считается один шаг;
    patience    - сколько эпох подряд ждать улучшения потерь на проверочной
                  выборке, прежде чем остановиться;
    class_weights - веса классов в функции потерь (None - все равны 1).
    """
    epochs: int = 40
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 5
    class_weights: tuple = None
    seed: int = 42


def set_seed(seed):
    """Фиксирует генераторы случайных чисел: одинаковый запуск даёт
    одинаковые веса и метрики."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loss(class_weights=None):
    weight = (torch.tensor(class_weights, dtype=torch.float32)
              if class_weights is not None else None)
    return nn.CrossEntropyLoss(weight=weight)


def balanced_class_weights(targets, num_classes=3):
    """Веса классов, обратные их частоте: w_k = N / (K * N_k)."""
    counts = np.bincount(np.asarray(targets), minlength=num_classes)
    return tuple(float(len(targets) / (num_classes * count))
                 for count in counts)


def evaluate_loss(model, inputs, targets, loss_function, batch_size=256):
    """Средняя функция потерь на выборке (без обучения). Если у классов
    есть веса, среднее по пакету взвешенное, и пакеты складываются с теми
    же весами."""
    model.eval()
    total = total_weight = 0.0
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            logits = model(inputs[start:start + batch_size])
            batch_targets = targets[start:start + batch_size]
            weight = (len(batch_targets) if loss_function.weight is None
                      else loss_function.weight[batch_targets].sum().item())
            total += loss_function(logits, batch_targets).item() * weight
            total_weight += weight
    return total / total_weight


def train_model(model, train_data, validation_data, config, verbose=False):
    """Обучает модель оптимизатором Adam.

    train_data, validation_data - пары (тензор номеров слов, тензор меток).
    После каждой эпохи считаются потери и метрики на обеих выборках;
    в конце модель возвращается к весам эпохи с наименьшими потерями
    на проверочной выборке. Возвращает журнал: список словарей по эпохам.
    """
    set_seed(config.seed)
    train_inputs, train_targets = train_data
    validation_inputs, validation_targets = validation_data
    loss_function = make_loss(config.class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    order_generator = torch.Generator().manual_seed(config.seed)
    history = []
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    for epoch in range(1, config.epochs + 1):
        model.train()
        started = time.perf_counter()
        order = torch.randperm(len(train_inputs), generator=order_generator)
        for start in range(0, len(order), config.batch_size):
            batch = order[start:start + config.batch_size]
            optimizer.zero_grad()
            loss = loss_function(model(train_inputs[batch]),
                                 train_targets[batch])
            loss.backward()
            optimizer.step()
        seconds = time.perf_counter() - started
        record = {"epoch": epoch, "seconds": seconds}
        for prefix, inputs, targets in (
                ("train", train_inputs, train_targets),
                ("validation", validation_inputs, validation_targets)):
            record[f"{prefix}_loss"] = evaluate_loss(
                model, inputs, targets, loss_function)
            metrics = classification_metrics(
                targets.numpy(), predict_proba(model, inputs))
            record[f"{prefix}_accuracy"] = metrics["accuracy"]
            record[f"{prefix}_macro_f1"] = metrics["macro_f1"]
        improved = record["validation_loss"] < best_loss - 1e-4
        record["best"] = improved
        history.append(record)
        if verbose:
            print(f"эпоха {epoch:2d}: потери {record['train_loss']:.4f} / "
                  f"{record['validation_loss']:.4f}, accuracy "
                  f"{record['train_accuracy']:.3f} / "
                  f"{record['validation_accuracy']:.3f}, {seconds:.2f} с")
        if improved:
            best_loss = record["validation_loss"]
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return history


def best_epoch(history):
    """Запись журнала той эпохи, к весам которой вернулась модель."""
    return [record for record in history if record["best"]][-1]
