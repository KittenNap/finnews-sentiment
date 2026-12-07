"""Нейронные сети для классификации тональности предложений.

Все модели принимают тензор номеров слов [B, L] (0 - заполнитель)
и возвращают ненормированные оценки классов (логиты) [B, 3];
вероятности получаются функцией softmax, она же входит в функцию потерь
CrossEntropyLoss.
"""
import torch
from torch import nn

from finnews.text import PAD_ID

ACTIVATIONS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "sigmoid": nn.Sigmoid,
}


def masked_mean(vectors, mask):
    """Среднее векторов по позициям, где mask истинна: [B, L, d] -> [B, d].
    mask [B, L] отмечает настоящие слова (не заполнители)."""
    weights = mask.unsqueeze(-1).to(vectors.dtype)
    counts = weights.sum(dim=1).clamp(min=1.0)
    return (vectors * weights).sum(dim=1) / counts


def masked_max(vectors, mask):
    """Максимум по позициям, где mask истинна: [B, L, d] -> [B, d]."""
    expanded = mask.unsqueeze(-1)
    filled = vectors.masked_fill(~expanded, torch.finfo(vectors.dtype).min)
    pooled = filled.max(dim=1).values
    # пустое предложение (одни заполнители) даёт нули, а не минимум float
    return torch.where(expanded.any(dim=1), pooled, torch.zeros_like(pooled))


def make_embedding(vocabulary_size, embedding_dim, pretrained=None):
    """Слой векторных представлений слов: таблица [словарь, d], строка
    которой - вектор слова. pretrained - готовая матрица (GloVe), она
    дообучается вместе с сетью; без неё начальные векторы случайные."""
    if pretrained is None:
        return nn.Embedding(vocabulary_size, embedding_dim,
                            padding_idx=PAD_ID)
    return nn.Embedding.from_pretrained(pretrained.clone(), freeze=False,
                                        padding_idx=PAD_ID)


class HiddenLayer(nn.Module):
    """Полносвязный слой h' = f(W h + b), при residual=True
    с обходным соединением h' = h + f(W h + b)."""

    def __init__(self, input_size, output_size, activation, dropout,
                 residual):
        super().__init__()
        if residual and input_size != output_size:
            raise ValueError("обходное соединение требует равных размеров")
        self.linear = nn.Linear(input_size, output_size)
        self.activation = ACTIVATIONS[activation]()
        self.dropout = nn.Dropout(dropout)
        self.residual = residual

    def forward(self, hidden):
        output = self.dropout(self.activation(self.linear(hidden)))
        return hidden + output if self.residual else output


class MeanEmbeddingClassifier(nn.Module):
    """Базовая сеть: слой векторных представлений слов -> усреднение по
    предложению -> hidden_layers полносвязных слоёв -> выходной слой.

    Порядок слов не учитывается («мешок слов» в пространстве векторов).
    Обходные соединения (residual=True) ставятся на скрытые слои
    со 2-го по последний: у них размер входа равен размеру выхода.
    hidden_layers=0 - линейный классификатор над средним вектором.
    pretrained - матрица готовых векторов слов (тогда embedding_dim
    берётся из неё).
    """

    def __init__(self, vocabulary_size, embedding_dim=64, hidden_size=64,
                 hidden_layers=1, activation="relu", residual=False,
                 dropout=0.3, num_classes=3, pretrained=None):
        super().__init__()
        self.embedding = make_embedding(vocabulary_size, embedding_dim,
                                        pretrained)
        embedding_dim = self.embedding.embedding_dim
        self.input_dropout = nn.Dropout(dropout)
        layers = []
        size = embedding_dim
        for number in range(hidden_layers):
            layers.append(HiddenLayer(size, hidden_size, activation, dropout,
                                      residual=residual and number > 0))
            size = hidden_size
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(size, num_classes)

    def sentence_vector(self, token_ids):
        return masked_mean(self.embedding(token_ids), token_ids != PAD_ID)

    def forward(self, token_ids):
        pooled = self.input_dropout(self.sentence_vector(token_ids))
        return self.output(self.hidden(pooled))


class TextCNN(nn.Module):
    """Свёрточная сеть по словам (Kim, 2014): свёртки шириной 2, 3, 4 слова
    находят словосочетания («profit rose», «net loss widened»), максимум
    по позициям выбирает самый сильный отклик каждого фильтра."""

    def __init__(self, vocabulary_size, embedding_dim=64, filters=64,
                 kernel_sizes=(2, 3, 4), dropout=0.4, num_classes=3,
                 pretrained=None):
        super().__init__()
        self.embedding = make_embedding(vocabulary_size, embedding_dim,
                                        pretrained)
        embedding_dim = self.embedding.embedding_dim
        self.kernel_sizes = tuple(kernel_sizes)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(embedding_dim, filters, size, padding=size - 1)
            for size in self.kernel_sizes)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(filters * len(self.kernel_sizes),
                                num_classes)

    def forward(self, token_ids):
        vectors = self.embedding(token_ids).transpose(1, 2)  # [B, d, L]
        valid = token_ids != PAD_ID
        pooled = []
        for size, convolution in zip(self.kernel_sizes, self.convolutions):
            responses = torch.relu(convolution(vectors))  # [B, F, L+size-1]
            # окно на выходе свёртки валидно, если задевает хотя бы
            # одно настоящее слово
            window_valid = nn.functional.max_pool1d(
                nn.functional.pad(valid.float(), (size - 1, size - 1)
                                  ).unsqueeze(1),
                kernel_size=size, stride=1).squeeze(1).bool()
            pooled.append(masked_max(responses.transpose(1, 2),
                                     window_valid))
        return self.output(self.dropout(torch.cat(pooled, dim=1)))


class BiLSTMClassifier(nn.Module):
    """Двунаправленная рекуррентная сеть LSTM: читает предложение слева
    направо и справа налево, поэтому может учитывать порядок слов. Вектор
    предложения - конкатенация максимума и среднего по выходам всех
    шагов."""

    def __init__(self, vocabulary_size, embedding_dim=64, hidden_size=64,
                 dropout=0.4, num_classes=3, pretrained=None):
        super().__init__()
        self.embedding = make_embedding(vocabulary_size, embedding_dim,
                                        pretrained)
        embedding_dim = self.embedding.embedding_dim
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True,
                            bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(4 * hidden_size, num_classes)

    def forward(self, token_ids):
        mask = token_ids != PAD_ID
        lengths = mask.sum(dim=1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embedding(token_ids), lengths.cpu(), batch_first=True,
            enforce_sorted=False)
        outputs, _state = self.lstm(packed)
        outputs, _lengths = nn.utils.rnn.pad_packed_sequence(
            outputs, batch_first=True, total_length=token_ids.shape[1])
        pooled = torch.cat([masked_max(outputs, mask),
                            masked_mean(outputs, mask)], dim=1)
        return self.output(self.dropout(pooled))


def count_parameters(model):
    """Число обучаемых параметров."""
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)
