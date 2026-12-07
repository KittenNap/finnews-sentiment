"""Предобученные векторы слов GloVe (Pennington et al., 2014).

Векторы glove.6B.100d обучены на 6 млрд слов Википедии и новостного
корпуса Gigaword: близкие по смыслу слова (profit / earnings,
fell / declined) имеют близкие векторы. Ими вместо случайных чисел
инициализируется слой векторных представлений сети.
"""
from pathlib import Path

import numpy as np
import torch

from finnews.text import PAD_ID

GLOVE_HANDLE = "danielwillgeorge/glove6b100dtxt"
GLOVE_FILE = "glove.6B.100d.txt"


def download_glove():
    """Скачивает векторы через kagglehub (347 МБ, один раз - кэш
    ~/.cache/kagglehub) и возвращает путь к текстовому файлу."""
    import kagglehub

    return Path(kagglehub.dataset_download(GLOVE_HANDLE)) / GLOVE_FILE


def glove_matrix(path, vocabulary, seed=42):
    """Матрица [размер словаря, 100] для nn.Embedding.

    Слова словаря, найденные в GloVe, получают свой вектор; не найденные -
    случайный вектор с тем же разбросом, что у векторов GloVe;
    заполнитель - нулевой вектор. Возвращает (матрица, доля найденных).
    """
    wanted = vocabulary.index
    found = {}
    with open(path, encoding="utf-8") as source:
        for line in source:
            word, rest = line.split(" ", 1)
            if word in wanted:
                found[word] = np.array(rest.split(), dtype=np.float32)
    dimension = len(next(iter(found.values())))
    spread = float(np.std(np.stack(list(found.values()))))
    generator = np.random.default_rng(seed)
    matrix = generator.normal(0.0, spread,
                              (len(vocabulary), dimension)).astype(np.float32)
    for word, vector in found.items():
        matrix[wanted[word]] = vector
    matrix[PAD_ID] = 0.0
    real_words = len(vocabulary) - 2  # без <pad> и <unk>
    return torch.from_numpy(matrix), len(found) / real_words
