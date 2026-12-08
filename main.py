"""Консольная программа: определяет направление курса по тексту заявки.

Примеры:
    python main.py "Хочу научиться программировать на Python"
    python main.py --version baseline "Курс английского для школьника"
    python main.py --version gpu "Дизайн логотипов"      # нужен PyTorch и видеокарта
    python main.py                                        # интерактивный режим
"""

import argparse
import sys

from classifier import (UNKNOWN, BaselineClassifier, OptimizedClassifier,
                        load_dataset, train)


def build(version):
    model = train(*load_dataset("train.csv"))
    if version == "baseline":
        return BaselineClassifier(model)
    if version == "gpu":
        return OptimizedClassifier(model, backend="torch", device="cuda")
    return OptimizedClassifier(model)


def answer(clf, text):
    if not text.strip():
        return "Пустая заявка: введите текст"
    category, conf = clf.predict_one(text)
    if category == UNKNOWN:
        return f"Категория: {UNKNOWN} (нет знакомых слов, нужна ручная обработка)"
    return f"Категория: {category} (уверенность {conf:.0%})"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Классификатор заявок SchoolSkills.pro")
    ap.add_argument("text", nargs="*", help="текст заявки")
    ap.add_argument("--version", choices=["baseline", "optimized", "gpu"], default="optimized")
    args = ap.parse_args(argv)
    try:
        clf = build(args.version)
    except Exception as e:  # нет PyTorch / нет видеокарты / нет библиотек CUDA
        print(f"Версия {args.version} недоступна: {e}")
        return 1
    if args.text:
        print(answer(clf, " ".join(args.text)))
        return 0
    print("Введите заявку (пустая строка — выход):")
    for line in sys.stdin:
        if not line.strip():
            break
        print(answer(clf, line))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
