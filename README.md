# Тональность корпоративных новостей: нейронная сеть на PyTorch

Учебный проект по эксплуатационной практике (Московский университет имени
С. Ю. Витте, направление «Прикладная информатика», 2026). Тема —
«Применение нейронных сетей для анализа корпоративных новостей».

**Задача.** По предложению из англоязычной корпоративной новости определить
его тональность с точки зрения инвестора: негативная, нейтральная или
позитивная. Требование задания — accuracy не ниже 70 %.

## Результаты

Тестовая выборка, 726 предложений; среднее по 5 обучениям с разными seed
(ELECTRA-small — по 3).

| модель | accuracy | macro-F1 |
|---|---|---|
| ответ «всегда нейтральная» | 0,594 | 0,248 |
| первый вариант сети: среднее векторов слов + полносвязный слой | 0,755 | 0,692 |
| TF-IDF + логистическая регрессия (без нейронной сети) | 0,778 | 0,728 |
| свёрточная сеть + векторы GloVe | 0,789 | 0,749 |
| **дообученный трансформер ELECTRA-small** | **0,849** | **0,830** |

Варианты выбирались по проверочной выборке; тестовая — только для итоговой
оценки. Значимо лучше логистической регрессии только ELECTRA-small (критерий
Макнемара, p < 0,001); у свёрточной сети разница с ней незначима.

## Данные

[Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news):
4846 предложений из новостей финских компаний, каждое оценили 5–8 разметчиков
(исследователи и магистранты финансовых специальностей); после очистки 4836,
разбиение 3384 / 726 / 726 с сохранением долей классов. Копия исходных файлов
лежит в `data/raw`, описание и лицензия (CC BY-NC-SA 3.0) — в
[`data/README.md`](data/README.md).

## Структура

```
data/raw, data/processed    исходный и очищенный наборы данных
src/finnews/                код: данные, токенизация, модели, обучение,
                            метрики, модель времени обучения, графики
notebooks/
  01_data_analysis.ipynb        анализ, очистка и разбиение данных
  02_base_model.ipynb           первый вариант сети, расчёт слоёв по формулам
  03_topology_and_speed.ipynb   подбор топологии, скорость обучения
  04_improvements.ipynb         улучшения и итоговая оценка
models/                     веса обученных сетей (кроме трансформера)
results/                    метрики (JSON, CSV) и рисунки
```

## Запуск

Нужен Python 3.10–3.13 (для 3.14 у закреплённых версий NumPy и SciPy нет
готовых сборок); видеокарта не нужна.

Linux и macOS:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/jupyter lab notebooks/
```

Windows:

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\jupyter lab notebooks
```

Блокноты выполняются по порядку, от 01 к 04. Долгие обучения в блокнотах 03
и 04 повторно не запускаются: результаты читаются из `results/`. Чтобы
пересчитать их, поставьте в блокноте `RERUN = True` (03 — около 20 минут,
04 — около часа на 4-ядерном процессоре; для 04 нужен интернет: скачиваются
векторы GloVe и модель ELECTRA-small).

Оценить свою новость первым вариантом сети (из папки `src`):

```python
import torch
from finnews import LABELS, models, text

saved = torch.load("../models/base_model.pt")
model = models.MeanEmbeddingClassifier(len(saved["vocabulary"]), **saved["config"])
model.load_state_dict(saved["state_dict"])
model.eval()
index = {word: number for number, word in enumerate(saved["vocabulary"])}
words = text.tokenize("Operating profit rose to EUR 5.3 mn .")
ids = torch.tensor([[index.get(word, text.UNKNOWN_ID) for word in words]])
probabilities = torch.softmax(model(ids), dim=1)[0]
print(LABELS[int(probabilities.argmax())], probabilities.tolist())
```

Все случайные генераторы зафиксированы. На другом процессоре или с другими
версиями библиотек метрики могут немного отличаться, а замеры времени
в блокноте 03 отличаться будут.
