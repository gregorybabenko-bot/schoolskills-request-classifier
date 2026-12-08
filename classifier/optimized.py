"""Оптимизированная версия вычислений модели.

1. Пакетная обработка: заявки собираются в пакеты (batch_size) и для всего
   пакета ответ модели считается одним матричным умножением X @ W + b.
2. Векторизованный softmax по всему пакету, без циклов Python.
3. Тип данных float32 по умолчанию: вдвое меньше памяти, как на GPU.
4. backend="torch": те же операции через PyTorch на устройстве device
   ("cuda" — видеокарта NVIDIA, "cpu" — процессор). Без видеокарты
   выбор "cuda" вызывает ошибку, а не тихую подмену на CPU.
"""

import numpy as np

from .common import UNKNOWN, tokenize


class OptimizedClassifier:
    def __init__(self, model, batch_size=1024, dtype="float32", backend="numpy", device="cpu"):
        if batch_size < 1:
            raise ValueError("batch_size должен быть >= 1")
        self.vocab = model.vocab
        self.classes = model.classes
        self.batch_size = batch_size
        self.dtype = np.dtype(dtype)
        self.backend = backend
        if backend == "numpy":
            self.w = model.weights.astype(self.dtype)
            self.b = model.bias.astype(self.dtype)
        elif backend == "torch":
            import torch
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("GPU NOT TESTED: CUDA-совместимая видеокарта не найдена")
            self._torch = torch
            self.device = torch.device(device)
            tdtype = getattr(torch, self.dtype.name)
            self.w = torch.tensor(model.weights, dtype=tdtype, device=self.device)
            self.b = torch.tensor(model.bias, dtype=tdtype, device=self.device)
        else:
            raise ValueError("backend: numpy или torch")

    def _vectorize(self, texts):
        """Разреженное заполнение: только индексы встретившихся слов."""
        rows, cols = [], []
        for i, text in enumerate(texts):
            for w in tokenize(text):
                j = self.vocab.get(w)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        x = np.zeros((len(texts), len(self.vocab)), dtype=self.dtype)
        np.add.at(x, (rows, cols), 1)
        return x

    def _scores(self, x):
        if self.backend == "numpy":
            z = x @ self.w + self.b
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            return p.argmax(axis=1), p.max(axis=1)
        torch = self._torch
        xt = torch.from_numpy(x).to(self.device, non_blocking=True)
        p = torch.softmax(xt @ self.w + self.b, dim=1)
        conf, best = p.max(dim=1)
        return best.cpu().numpy(), conf.cpu().numpy()

    def predict(self, texts):
        """Возвращает список (категория, уверенность) для списка заявок."""
        result = []
        for start in range(0, len(texts), self.batch_size):
            x = self._vectorize(texts[start:start + self.batch_size])
            best, conf = self._scores(x)
            known = x.sum(axis=1) > 0
            for k in range(len(best)):
                if known[k]:
                    result.append((self.classes[best[k]], float(conf[k])))
                else:
                    result.append((UNKNOWN, 0.0))
        return result

    def predict_one(self, text):
        return self.predict([text])[0]
