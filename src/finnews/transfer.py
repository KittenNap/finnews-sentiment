"""Перенос обучения: дообучение предобученной языковой модели-трансформера.

Модель (по умолчанию ELECTRA-small, 13,5 млн параметров) заранее обучена
на больших англоязычных корпусах и уже «знает» значения и сочетания слов;
поверх её представления предложения ставится новый выходной слой на 3
класса, и вся сеть дообучается на наших данных с малым шагом обучения.

Модели из семейства FinBERT (ProsusAI/finbert) здесь сознательно
не используются: их дообучали на этом же наборе Financial PhraseBank,
и оценка на нашей тестовой выборке была бы завышена утечкой данных.
"""
import copy
import time

import numpy as np
import torch

from finnews.evaluation import classification_metrics
from finnews.training import set_seed

PRETRAINED_NAME = "google/electra-small-discriminator"


def load_pretrained(name=PRETRAINED_NAME, num_classes=3):
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer)

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=num_classes)
    return tokenizer, model


def _batches(texts, size, order=None):
    order = np.arange(len(texts)) if order is None else order
    for start in range(0, len(order), size):
        yield order[start:start + size]


def predict_proba_texts(model, tokenizer, texts, batch_size=64,
                        max_length=128):
    """Вероятности классов для списка предложений."""
    model.eval()
    parts = []
    with torch.no_grad():
        for indices in _batches(texts, batch_size):
            batch = tokenizer([texts[index] for index in indices],
                              padding=True, truncation=True,
                              max_length=max_length, return_tensors="pt")
            parts.append(torch.softmax(model(**batch).logits, dim=1).numpy())
    return np.concatenate(parts)


def fine_tune(model, tokenizer, train_texts, train_targets, validation_texts,
              validation_targets, epochs=4, batch_size=32,
              learning_rate=1e-4, weight_decay=0.01, warmup_share=0.1,
              max_length=128, seed=42, verbose=False):
    """Дообучает модель оптимизатором AdamW с линейным разогревом и
    затуханием шага обучения. Пакеты дополняются только до длины
    самого длинного предложения в пакете. В конце возвращаются веса эпохи
    с наименьшими потерями на проверочной выборке. Возвращает журнал."""
    from transformers import get_linear_schedule_with_warmup

    set_seed(seed)
    train_targets = np.asarray(train_targets)
    validation_targets = np.asarray(validation_targets)
    steps_per_epoch = (len(train_texts) + batch_size - 1) // batch_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(warmup_share * steps_per_epoch * epochs),
        steps_per_epoch * epochs)
    loss_function = torch.nn.CrossEntropyLoss()
    generator = np.random.default_rng(seed)
    history = []
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        train_loss = 0.0
        for indices in _batches(train_texts, batch_size,
                                generator.permutation(len(train_texts))):
            batch = tokenizer([train_texts[index] for index in indices],
                              padding=True, truncation=True,
                              max_length=max_length, return_tensors="pt")
            targets = torch.tensor(train_targets[indices])
            optimizer.zero_grad()
            loss = loss_function(model(**batch).logits, targets)
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss += loss.item() * len(indices)
        seconds = time.perf_counter() - started
        probabilities = predict_proba_texts(model, tokenizer,
                                            validation_texts)
        metrics = classification_metrics(validation_targets, probabilities)
        record = {"epoch": epoch, "seconds": seconds,
                  "train_loss": train_loss / len(train_texts),
                  "validation_loss": metrics["log_loss"],
                  "validation_accuracy": metrics["accuracy"],
                  "validation_macro_f1": metrics["macro_f1"]}
        record["best"] = record["validation_loss"] < best_loss - 1e-4
        if record["best"]:
            best_loss = record["validation_loss"]
            best_state = copy.deepcopy(model.state_dict())
        history.append(record)
        if verbose:
            print(f"эпоха {epoch}: потери {record['train_loss']:.4f} / "
                  f"{record['validation_loss']:.4f}, accuracy "
                  f"{record['validation_accuracy']:.3f}, "
                  f"{seconds / 60:.1f} мин", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return history
