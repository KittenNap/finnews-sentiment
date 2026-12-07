"""Метрики качества классификации и разбор ошибок."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             log_loss, precision_recall_fscore_support,
                             roc_auc_score)

from finnews import LABELS

# Предложения, придуманные для проверки адекватности: первые четыре - пары,
# различающиеся в основном одним словом, с противоположным смыслом.
HANDMADE = (
    ("Operating profit fell to EUR 2.1 mn from EUR 5.3 mn a year earlier .",
     "negative"),
    ("Operating profit rose to EUR 5.3 mn from EUR 2.1 mn a year earlier .",
     "positive"),
    ("The company 's net loss narrowed to EUR 0.4 mn from EUR 1.2 mn .",
     "positive"),
    ("The company 's net loss widened to EUR 1.2 mn from EUR 0.4 mn .",
     "negative"),
    ("The company won a EUR 30 mn order from a German customer .",
     "positive"),
    ("The annual general meeting will be held in Helsinki on 25 March .",
     "neutral"),
    ("Net sales did not increase in the third quarter .", "negative"),
)


def predict_proba(model, inputs, batch_size=256):
    """Вероятности классов (softmax от логитов), массив [N, 3]."""
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            logits = model(inputs[start:start + batch_size])
            parts.append(torch.softmax(logits, dim=1).numpy())
    return np.concatenate(parts)


def classification_metrics(targets, probabilities):
    """Метрики по истинным меткам и вероятностям классов.

    accuracy   - доля верных ответов (порог задания - 0,70);
    macro_f1   - среднее F1 по трём классам без учёта их размера: не даёт
                 скрыть плохое распознавание редкого негативного класса;
    log_loss   - средняя перекрёстная энтропия (уверенность в верном ответе);
    roc_auc    - площадь под ROC-кривой «класс против остальных», среднее
                 по классам; не зависит от порога решения.
    """
    targets = np.asarray(targets)
    predicted = probabilities.argmax(axis=1)
    classes = list(range(len(LABELS)))
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predicted, labels=classes, zero_division=0)
    return {
        "accuracy": float(accuracy_score(targets, predicted)),
        "macro_f1": float(f1_score(targets, predicted, average="macro",
                                   labels=classes, zero_division=0)),
        "log_loss": float(log_loss(targets, probabilities, labels=classes)),
        "roc_auc": float(roc_auc_score(targets, probabilities,
                                       multi_class="ovr", labels=classes)),
        "per_class": {
            label: {"precision": float(precision[number]),
                    "recall": float(recall[number]),
                    "f1": float(f1[number]),
                    "support": int(support[number])}
            for number, label in enumerate(LABELS)},
        "confusion": confusion_matrix(targets, predicted,
                                      labels=classes).tolist(),
    }


def errors_table(frame, targets, probabilities):
    """Ошибочно классифицированные предложения, самые уверенные ошибки
    первыми."""
    predicted = probabilities.argmax(axis=1)
    table = frame.copy()
    table["true"] = [LABELS[number] for number in targets]
    table["predicted"] = [LABELS[number] for number in predicted]
    table["confidence"] = probabilities.max(axis=1)
    wrong = table[np.asarray(targets) != predicted]
    return wrong.sort_values("confidence", ascending=False)


def accuracy_by_group(frame, targets, probabilities, column):
    """Accuracy в разрезе значения столбца (например, степени согласия
    разметчиков): показывает, где модель ошибается чаще."""
    correct = np.asarray(targets) == probabilities.argmax(axis=1)
    grouped = pd.DataFrame({column: frame[column].to_numpy(),
                            "correct": correct}).groupby(column)["correct"]
    return pd.DataFrame({"accuracy": grouped.mean(),
                         "count": grouped.size()})
