"""Серии экспериментов: одна конфигурация обучается с несколькими
начальными значениями генератора случайных чисел, метрики усредняются.

Разброс между запусками с разными seed показывает, какие различия между
конфигурациями реальны, а какие - случайность инициализации и порядка
пакетов.
"""
import time

import pandas as pd

from finnews import training
from finnews.evaluation import classification_metrics, predict_proba

METRIC_COLUMNS = ("accuracy", "macro_f1", "log_loss", "roc_auc")


def metric_record(targets, probabilities, prefix=""):
    """Плоская запись метрик (для таблицы запусков)."""
    metrics = classification_metrics(targets, probabilities)
    record = {f"{prefix}{name}": metrics[name] for name in METRIC_COLUMNS}
    record[f"{prefix}negative_f1"] = metrics["per_class"]["negative"]["f1"]
    return record


def run_seeds(build_model, tensors, seeds, training_overrides=None,
              extra_splits=(), keep=None):
    """Обучает build_model() для каждого seed.

    Метрики проверочной выборки пишутся без приставки (по ним выбираются
    варианты), метрики выборок extra_splits - с приставкой «<имя>_»
    (только для отчёта). keep - словарь, куда по seed складываются
    обученная модель, журнал обучения и вероятности по выборкам.
    Возвращает список записей.
    """
    records = []
    for seed in seeds:
        training.set_seed(seed)
        model = build_model()
        config = training.TrainingConfig(seed=seed,
                                         **(training_overrides or {}))
        started = time.perf_counter()
        history = training.train_model(model, tensors["train"],
                                       tensors["validation"], config)
        seconds = time.perf_counter() - started
        record = {
            "seed": seed,
            "epochs": len(history),
            "best_epoch": training.best_epoch(history)["epoch"],
            "train_seconds": sum(item["seconds"] for item in history),
            "total_seconds": seconds,
        }
        probabilities = {}
        for split in ("validation", *extra_splits):
            inputs, targets = tensors[split]
            probabilities[split] = predict_proba(model, inputs)
            prefix = "" if split == "validation" else f"{split}_"
            record.update(metric_record(targets.numpy(),
                                        probabilities[split], prefix))
        records.append(record)
        if keep is not None:
            keep[seed] = {"model": model, "history": history,
                          "probabilities": probabilities}
    return records


def summarize(frame, keys, metrics=("accuracy", "macro_f1", "log_loss",
                                     "negative_f1", "best_epoch",
                                     "train_seconds")):
    """Среднее и стандартное отклонение метрик по seed для каждой
    конфигурации (keys - столбцы, задающие конфигурацию)."""
    grouped = frame.groupby(list(keys), dropna=False)
    means = grouped[list(metrics)].mean().add_suffix("_mean")
    deviations = grouped[list(metrics)].std(ddof=1).add_suffix("_std")
    return pd.concat([means, deviations], axis=1).reset_index()
