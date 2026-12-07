"""Загрузка набора Financial PhraseBank, очистка и разбиение на выборки.

Набор (Malo et al., 2014) - 4846 предложений из англоязычных новостей
финских компаний. Размечали 16 человек (исследователи и магистранты
финансовых специальностей), каждое предложение - от 5 до 8 из них, с точки
зрения инвестора: позитивная, нейтральная или негативная новость для курса
акций.
Файлы Sentences_<N>Agree.txt содержат предложения, по которым согласны
больше N % разметчиков; по ним для каждого предложения восстанавливается
степень согласия (50, 66, 75 или 100 %).
"""
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from finnews import LABELS

DATASET_HANDLE = "ankurzing/sentiment-analysis-for-financial-news"
PHRASEBANK_DIR = "FinancialPhraseBank"
# степень согласия разметчиков -> файл; от сильной к слабой
AGREEMENT_FILES = {
    100: "Sentences_AllAgree.txt",
    75: "Sentences_75Agree.txt",
    66: "Sentences_66Agree.txt",
    50: "Sentences_50Agree.txt",
}
# файлы выпуска кодированы в ISO-8859-1 (latin-1)
SOURCE_ENCODING = "latin-1"
SPLIT_SEED = 42


def download_raw(raw_dir):
    """Скачивает набор с Kaggle через kagglehub и копирует файлы
    Financial PhraseBank в raw_dir. Учётная запись Kaggle не нужна:
    набор публичный. Возвращает путь к копии."""
    import kagglehub

    cache_path = Path(kagglehub.dataset_download(DATASET_HANDLE))
    target = Path(raw_dir)
    target.mkdir(parents=True, exist_ok=True)
    for source in sorted((cache_path / PHRASEBANK_DIR).iterdir()):
        shutil.copy2(source, target / source.name)
    return target


def read_phrasebank_file(path):
    """Читает файл формата «предложение@метка», возвращает список пар."""
    text = Path(path).read_bytes().decode(SOURCE_ENCODING)
    pairs = []
    for line in text.splitlines():
        if not line.strip():
            continue
        sentence, label = line.rsplit("@", 1)
        label = label.strip()
        if label not in LABELS:
            raise ValueError(f"неизвестная метка {label!r} в {path}")
        pairs.append((sentence.strip(), label))
    return pairs


def load_phrasebank(raw_dir):
    """Собирает таблицу text/label/agreement из файлов выпуска.

    Основа - самый полный файл (согласие > 50 %); степень согласия
    предложения - наибольший порог, в файле которого оно встречается
    с той же меткой.
    """
    raw_dir = Path(raw_dir)
    agreement_of = {}
    for level in sorted(AGREEMENT_FILES):  # 50, 66, 75, 100: сильнее - позже
        for pair in read_phrasebank_file(raw_dir / AGREEMENT_FILES[level]):
            agreement_of[pair] = level
    rows = [
        {"text": sentence, "label": label,
         "agreement": agreement_of[(sentence, label)]}
        for sentence, label in read_phrasebank_file(
            raw_dir / AGREEMENT_FILES[50])
    ]
    return pd.DataFrame(rows)


def repair_mojibake(sentence):
    """Восстанавливает буквы, испорченные двойной перекодировкой.

    В выпуске набора UTF-8 был однажды прочитан как CP850, а символы
    псевдографики заменены на «+»: «Seppälä» превратилось в «Sepp+ñl+ñ»
    (байты C3 A4 -> CP850 «├ñ» -> «+ñ»). Для пары «+символ» восстанавливается
    двухбайтовая UTF-8 последовательность C3 xx; замена принимается, только
    если получилась буква из списка REPAIRABLE_LETTERS (скандинавские
    и португальские названия), иначе фрагмент остаётся как есть.
    Возвращает (исправленный текст, число исправлений).
    """
    repaired = []
    fixes = 0
    position = 0
    while position < len(sentence):
        pair = sentence[position:position + 2]
        letter = _repaired_letter(pair)
        if letter:
            repaired.append(letter)
            fixes += 1
            position += 2
        else:
            repaired.append(sentence[position])
            position += 1
    return "".join(repaired), fixes


REPAIRABLE_LETTERS = set("äÄåÅöÖáãêéüÜ")


def _repaired_letter(pair):
    if len(pair) != 2 or pair[0] != "+":
        return None
    try:
        tail = pair[1].encode("cp850")
    except UnicodeEncodeError:
        return None
    if not 0x80 <= tail[0] <= 0xBF:
        return None
    letter = bytes([0xC3, tail[0]]).decode("utf-8")
    return letter if letter in REPAIRABLE_LETTERS else None


def clean(frame):
    """Исправляет испорченные буквы (repair_mojibake) и удаляет повторы
    предложений.

    Повтор с той же меткой оставляется один раз; если одно и то же
    предложение размечено по-разному, удаляются все его копии: верную
    метку восстановить нельзя. Повторы, попавшие в разные выборки, завышали
    бы оценку качества (модель «видела» тестовый пример при обучении).
    Возвращает (очищенная таблица, отчёт о числе изменённых и удалённых
    строк).
    """
    frame = frame.copy()
    repairs = [repair_mojibake(sentence) for sentence in frame["text"]]
    frame["text"] = [sentence for sentence, _fixes in repairs]
    labels_per_text = frame.groupby("text")["label"].nunique()
    conflicting = set(labels_per_text[labels_per_text > 1].index)
    without_conflicts = frame[~frame["text"].isin(conflicting)]
    deduplicated = without_conflicts.drop_duplicates(subset=["text"])
    report = {
        "rows_before": len(frame),
        "repaired_rows": sum(fixes > 0 for _sentence, fixes in repairs),
        "repaired_letters": sum(fixes for _sentence, fixes in repairs),
        "conflicting_texts": len(conflicting),
        "conflicting_rows": len(frame) - len(without_conflicts),
        "duplicate_rows": len(without_conflicts) - len(deduplicated),
        "rows_after": len(deduplicated),
    }
    return deduplicated.reset_index(drop=True), report


def split(frame, validation_share=0.15, test_share=0.15, seed=SPLIT_SEED):
    """Стратифицированное разбиение на обучающую, проверочную и тестовую
    выборки: доли классов в каждой части совпадают с исходными.
    Возвращает копию таблицы со столбцом split (train/validation/test)."""
    rest, test = train_test_split(
        frame, test_size=test_share, stratify=frame["label"],
        random_state=seed)
    train, validation = train_test_split(
        rest, test_size=validation_share / (1 - test_share),
        stratify=rest["label"], random_state=seed)
    result = frame.copy()
    result.loc[train.index, "split"] = "train"
    result.loc[validation.index, "split"] = "validation"
    result.loc[test.index, "split"] = "test"
    return result


def label_ids(labels):
    """Метки-строки -> номера классов (порядок LABELS)."""
    index = {label: number for number, label in enumerate(LABELS)}
    return [index[label] for label in labels]


def load_processed(path):
    """Читает подготовленную таблицу и делит её по столбцу split."""
    frame = pd.read_csv(path, encoding="utf-8")
    return {name: frame[frame["split"] == name].reset_index(drop=True)
            for name in ("train", "validation", "test")}
