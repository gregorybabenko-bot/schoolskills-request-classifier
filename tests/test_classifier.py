"""Автоматические тесты: python -m unittest discover -s tests -v"""

import io
import unittest
from contextlib import redirect_stdout

import numpy as np

import main
from classifier import (CATEGORIES, UNKNOWN, BaselineClassifier, OptimizedClassifier,
                        load_dataset, tokenize, train)
from benchmark import make_requests


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train(*load_dataset("train.csv"))
        cls.base = BaselineClassifier(cls.model)
        cls.opt = OptimizedClassifier(cls.model)
        cls.test_x, cls.test_y = load_dataset("test.csv")

    def test_tokenize_russian_and_yo(self):
        self.assertEqual(tokenize("Ребёнок учит Английский!"), ["ребен", "учит", "англи"])

    def test_tokenize_rejects_non_string(self):
        with self.assertRaises(TypeError):
            tokenize(None)

    def test_three_categories_in_data(self):
        _, labels = load_dataset("train.csv")
        self.assertEqual(set(labels), set(CATEGORIES))

    def test_examples(self):
        cases = {"Хочу научиться программировать на Python": "Программирование",
                 "Нарисовать логотип в Figma": "Дизайн",
                 "Курс английского для школьника": "Иностранные языки"}
        for text, expected in cases.items():
            for clf in (self.base, self.opt):
                self.assertEqual(clf.predict_one(text)[0], expected, text)

    def test_unknown_and_empty(self):
        for clf in (self.base, self.opt):
            self.assertEqual(clf.predict_one("купить велосипед"), (UNKNOWN, 0.0))
            self.assertEqual(clf.predict_one(""), (UNKNOWN, 0.0))

    def test_confidence_range(self):
        for clf in (self.base, self.opt):
            for _, conf in clf.predict(self.test_x):
                self.assertTrue(1 / 3 <= conf <= 1.0)

    def test_accuracy_on_test_set(self):
        for clf in (self.base, self.opt):
            pred = [c for c, _ in clf.predict(self.test_x)]
            acc = np.mean([p == y for p, y in zip(pred, self.test_y)])
            self.assertGreaterEqual(acc, 0.85)

    def test_versions_agree(self):
        requests = make_requests(3000)
        b = self.base.predict(requests)
        for bs in (1, 7, 1024):
            o = OptimizedClassifier(self.model, batch_size=bs).predict(requests)
            self.assertEqual([c for c, _ in b], [c for c, _ in o])
            self.assertLess(max(abs(x[1] - y[1]) for x, y in zip(b, o)), 1e-4)

    def test_float64_matches_baseline_exactly(self):
        o = OptimizedClassifier(self.model, dtype="float64").predict(self.test_x)
        b = self.base.predict(self.test_x)
        self.assertLess(max(abs(x[1] - y[1]) for x, y in zip(b, o)), 1e-12)

    def test_training_is_deterministic(self):
        m2 = train(*load_dataset("train.csv"))
        self.assertTrue(np.array_equal(self.model.weights, m2.weights))

    def test_repeat_runs_stable(self):
        self.assertEqual(self.opt.predict(self.test_x), self.opt.predict(self.test_x))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            train([], [])
        with self.assertRaises(ValueError):
            OptimizedClassifier(self.model, batch_size=0)
        with self.assertRaises(ValueError):
            OptimizedClassifier(self.model, backend="opencl")

    def test_torch_backend_if_available(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("PyTorch не установлен")
        t = OptimizedClassifier(self.model, backend="torch", device="cpu")
        self.assertEqual([c for c, _ in t.predict(self.test_x)],
                         [c for c, _ in self.opt.predict(self.test_x)])
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                OptimizedClassifier(self.model, backend="torch", device="cuda")

    def test_cli(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main.main(["--version", "baseline", "Подготовка", "к", "IELTS"])
        self.assertEqual(code, 0)
        self.assertIn("Иностранные языки", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
