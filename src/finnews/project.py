"""Пути проекта и общие шаги блокнотов: чтение выборок и перевод их
в тензоры, сохранение результатов в JSON."""
import json
from pathlib import Path

import torch

from finnews import data, text

PROJECT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT / "data" / "raw"
PROCESSED_FILE = PROJECT / "data" / "processed" / "phrasebank_clean.csv"
RESULTS_DIR = PROJECT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = PROJECT / "models"
MAX_LENGTH = 64  # длиннее 64 токенов 0,09 % предложений
MIN_FREQUENCY = 2


def build_inputs(parts, min_frequency=MIN_FREQUENCY, max_length=MAX_LENGTH,
                 replace_numbers=True):
    """Строит словарь по обучающей выборке и переводит все выборки
    в пары (тензор номеров слов [N, max_length], тензор меток [N]).
    Возвращает (словарь, {имя выборки: пара})."""
    tokens = {name: [text.tokenize(sentence, replace_numbers)
                     for sentence in part["text"]]
              for name, part in parts.items()}
    vocabulary = text.Vocabulary(tokens["train"], min_frequency)
    tensors = {
        name: (text.encode_texts(tokens[name], vocabulary, max_length),
               torch.tensor(data.label_ids(parts[name]["label"])))
        for name in parts}
    return vocabulary, tensors


def save_json(value, name):
    """Сохраняет результат в results/<name>.json (для отчёта)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    # NaN в JSON не бывает: лучше ошибка здесь, чем нечитаемый файл
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")
    return path


def load_json(name):
    return json.loads((RESULTS_DIR / f"{name}.json").read_text(
        encoding="utf-8"))


def figure_path(name):
    return FIGURES_DIR / f"{name}.png"
