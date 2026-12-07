"""Токенизация, словарь и перевод предложений в тензоры номеров слов."""
import re
from collections import Counter

import torch

PAD_TOKEN = "<pad>"
UNKNOWN_TOKEN = "<unk>"
NUMBER_TOKEN = "<num>"
PAD_ID = 0
UNKNOWN_ID = 1

# слово из букв любого алфавита (с апострофом и дефисами: 's, pre-tax,
# seppälä), число (5.2, 100,000) или отдельный знак (%, $, скобки);
# всё приводится к нижнему регистру
LETTERS = r"[^\W\d_]+"
TOKEN_PATTERN = re.compile(
    rf"'?{LETTERS}(?:[-']{LETTERS})*|\d+(?:[.,]\d+)*|[^\w\s]|_")
NUMBER_PATTERN = re.compile(r"\d")


def tokenize(text, replace_numbers=True):
    """Делит предложение на токены. Числа заменяются общим токеном <num>:
    конкретные суммы почти не повторяются между новостями и только
    раздувают словарь, а направление изменения передают слова
    (rose, fell, increased)."""
    tokens = TOKEN_PATTERN.findall(text.lower())
    if replace_numbers:
        tokens = [NUMBER_TOKEN if NUMBER_PATTERN.match(token) else token
                  for token in tokens]
    return tokens


class Vocabulary:
    """Словарь «токен -> номер», построенный только по обучающей выборке.

    Номер 0 - заполнитель коротких предложений, 1 - неизвестный токен
    (встретился реже min_frequency раз или только вне обучения).
    """

    def __init__(self, token_lists, min_frequency=2):
        self.frequencies = Counter(
            token for tokens in token_lists for token in tokens)
        kept = sorted(
            (token for token, count in self.frequencies.items()
             if count >= min_frequency),
            key=lambda token: (-self.frequencies[token], token))
        self.tokens = [PAD_TOKEN, UNKNOWN_TOKEN] + kept
        self.index = {token: number
                      for number, token in enumerate(self.tokens)}

    def __len__(self):
        return len(self.tokens)

    def encode(self, tokens):
        return [self.index.get(token, UNKNOWN_ID) for token in tokens]

    def coverage(self, token_lists):
        """Доля токенов текста, которые есть в словаре."""
        total = known = 0
        for tokens in token_lists:
            total += len(tokens)
            known += sum(token in self.index for token in tokens)
        return known / total if total else 0.0


def encode_texts(token_lists, vocabulary, max_length):
    """Список токенизированных предложений -> тензор [N, max_length]
    номеров слов, дополненный нулями справа; длинные обрезаются."""
    encoded = torch.full((len(token_lists), max_length), PAD_ID,
                         dtype=torch.long)
    for row, tokens in enumerate(token_lists):
        ids = vocabulary.encode(tokens)[:max_length]
        encoded[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return encoded
