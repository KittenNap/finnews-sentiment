# Данные

## `raw/` — исходный набор Financial PhraseBank v1.0

Malo P., Sinha A., Korhonen P., Wallenius J., Takala P. Good debt or bad debt:
Detecting semantic orientations in economic texts // Journal of the Association
for Information Science and Technology. 2014. Vol. 65, № 4. P. 782–796.

Источник: Kaggle, набор
[ankurzing/sentiment-analysis-for-financial-news](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news).
Блокнот `notebooks/01_data_analysis.ipynb` скачивает его библиотекой
`kagglehub` (учётная запись Kaggle не нужна) и копирует файлы выпуска сюда;
копия хранится в репозитории, чтобы блокноты работали и без сети.

Лицензия набора — Creative Commons Attribution-NonCommercial-ShareAlike 3.0
(`raw/License.txt`): использование в некоммерческих учебных целях со ссылкой
на авторов.

| файл | содержимое |
|---|---|
| `Sentences_50Agree.txt` | все 4846 предложений: метку выбрали больше 50 % разметчиков |
| `Sentences_66Agree.txt` | больше 66 % разметчиков согласны |
| `Sentences_75Agree.txt` | больше 75 % согласны |
| `Sentences_AllAgree.txt` | все разметчики согласны (2264 предложения) |
| `README.txt`, `License.txt` | описание и лицензия от авторов |

Формат строки — `предложение@метка`, метка `positive`, `neutral` или
`negative`; кодировка ISO-8859-1.

## `processed/phrasebank_clean.csv`

Результат блокнота 1: 4836 предложений после очистки (исправлены испорченные
буквы, удалены повторы и противоречивые разметки). Столбцы:

| столбец | значение |
|---|---|
| `text` | предложение |
| `label` | тональность: `negative`, `neutral`, `positive` |
| `agreement` | степень согласия разметчиков: 50, 66, 75 (больше N %) или 100 |
| `split` | выборка: `train` (3384), `validation` (726), `test` (726) |

Это переработка исходного набора (исправлены буквы, удалены строки, добавлены
столбцы `agreement` и `split`); она распространяется на тех же условиях,
CC BY-NC-SA 3.0.

## Векторы слов GloVe

Блокнот 4 дополнительно скачивает через `kagglehub` векторы GloVe 6B 100d
(347 МБ, набор
[danielwillgeorge/glove6b100dtxt](https://www.kaggle.com/datasets/danielwillgeorge/glove6b100dtxt));
в репозиторий они не входят и хранятся в кэше `~/.cache/kagglehub`.
