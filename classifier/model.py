"""Небольшая модель машинного обучения: линейный softmax-классификатор
(логистическая регрессия на "мешке слов"), обучаемый градиентным спуском.

Обучение одно для обеих версий: базовая и оптимизированная реализации
отличаются только способом вычисления ответа модели (инференса).
"""

import numpy as np

from .common import CATEGORIES, tokenize


class LinearModel:
    """Обученные параметры: словарь признаков, веса W [слова x классы], смещения b."""

    def __init__(self, vocab, weights, bias, classes=CATEGORIES):
        self.vocab = vocab              # основа слова -> номер признака
        self.weights = weights          # np.ndarray, форма (len(vocab), len(classes))
        self.bias = bias                # np.ndarray, форма (len(classes),)
        self.classes = tuple(classes)


def _features(tokenized, vocab):
    x = np.zeros((len(tokenized), len(vocab)))
    for i, words in enumerate(tokenized):
        for w in words:
            j = vocab.get(w)
            if j is not None:
                x[i, j] += 1.0
    return x


def train(texts, labels, epochs=400, lr=0.5, l2=1e-3, classes=CATEGORIES):
    """Обучает модель полным градиентным спуском. Результат детерминирован."""
    if len(texts) != len(labels) or not texts:
        raise ValueError("Нужны непустые списки текстов и меток одинаковой длины")
    tokenized = [tokenize(t) for t in texts]
    vocab = {}
    for words in tokenized:
        for w in words:
            vocab.setdefault(w, len(vocab))
    x = _features(tokenized, vocab)
    pos = {c: k for k, c in enumerate(classes)}
    y = np.zeros((len(texts), len(classes)))
    y[np.arange(len(texts)), [pos[c] for c in labels]] = 1.0

    w = np.zeros((len(vocab), len(classes)))
    b = np.zeros(len(classes))
    n = len(texts)
    for _ in range(epochs):
        z = x @ w + b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        grad = (p - y) / n
        w -= lr * (x.T @ grad + l2 * w)
        b -= lr * grad.sum(axis=0)
    return LinearModel(vocab, w, b, classes)
