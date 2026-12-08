"""Общие функции: категории, загрузка данных, разбиение текста на признаки."""

import csv
import re
from pathlib import Path

CATEGORIES = ("Программирование", "Дизайн", "Иностранные языки")
UNKNOWN = "Не определено"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Служебные слова, которые не помогают определить направление курса.
STOP_WORDS = {
    "хочу", "для", "как", "мне", "нужен", "нужна", "нужно", "курс", "курса",
    "курсы", "научиться", "научите", "начинающих", "нуля", "лет", "ребенка",
    "школьника", "подростка", "сын", "дочь", "интересует", "основы", "или",
    "это", "что", "свой", "свою", "онлайн",
}
STEM_LENGTH = 5  # простое "стеммирование": первые 5 букв слова
_WORD_RE = re.compile(r"[а-яёa-z0-9+#]+")


def tokenize(text):
    """Возвращает список признаков (основ слов) для текста заявки."""
    if not isinstance(text, str):
        raise TypeError("Текст заявки должен быть строкой")
    words = _WORD_RE.findall(text.lower().replace("ё", "е"))
    return [w[:STEM_LENGTH] for w in words if len(w) >= 2 and w not in STOP_WORDS]


def load_dataset(name="train.csv"):
    """Читает CSV с колонками text, category. Возвращает (тексты, метки)."""
    path = Path(name)
    if not path.is_absolute() and not path.exists():
        path = DATA_DIR / name
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["category"] not in CATEGORIES:
            raise ValueError(f"Неизвестная категория в {path.name}: {r['category']}")
    return [r["text"] for r in rows], [r["category"] for r in rows]
