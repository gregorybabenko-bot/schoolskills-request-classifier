"""Базовая версия вычислений модели: "наивный" инференс на чистом Python.

Каждая заявка обрабатывается отдельно: строится полный вектор признаков
длиной в словарь, затем для каждого класса считается скалярное произведение
циклом по всем признакам. Так обычно выглядит первая, непродуманная реализация.
"""

import math

from .common import UNKNOWN, tokenize


class BaselineClassifier:
    def __init__(self, model):
        self.vocab = model.vocab
        self.classes = model.classes
        self.weights = model.weights.tolist()   # обычные списки Python
        self.bias = model.bias.tolist()

    def predict_one(self, text):
        x = [0.0] * len(self.vocab)
        known = False
        for w in tokenize(text):
            j = self.vocab.get(w)
            if j is not None:
                x[j] += 1.0
                known = True
        if not known:
            return UNKNOWN, 0.0
        scores = []
        for c in range(len(self.classes)):
            s = self.bias[c]
            for j in range(len(x)):
                s += x[j] * self.weights[j][c]
            scores.append(s)
        top = max(scores)
        exps = [math.exp(s - top) for s in scores]
        best = scores.index(top)
        return self.classes[best], exps[best] / sum(exps)

    def predict(self, texts):
        return [self.predict_one(t) for t in texts]
