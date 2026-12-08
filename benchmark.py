"""Сравнение базовой и оптимизированной версий (кейс-задача № 4).

Измеряет на одном и том же потоке заявок: время (медиана из N повторов),
пиковую память (tracemalloc), точность на test.csv, совпадение ответов
с базовой версией и стабильность повторных запусков. Отдельно — влияние
размера пакета (batch_size) и, если есть PyTorch, вычисления через PyTorch
на CPU и на GPU (без видеокарты пишется "GPU NOT TESTED").

Запуск:  python benchmark.py [--n 20000] [--repeats 5] [--json results/benchmark.json]
"""

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time
import tracemalloc
from datetime import datetime

from classifier import BaselineClassifier, OptimizedClassifier, load_dataset, train


def make_requests(n, seed=42):
    """Синтетический поток заявок: случайные склейки 1–2 фраз из test.csv."""
    texts, _ = load_dataset("test.csv")
    rnd = random.Random(seed)
    return [" ".join(rnd.sample(texts, rnd.randint(1, 2))) for _ in range(n)]


def measure(clf, requests, repeats, test_x, test_y, reference=None, trace_memory=True):
    clf.predict(requests[:100])                       # прогрев
    times, outputs = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = clf.predict(requests)
        times.append(time.perf_counter() - t0)
        outputs.append([c for c, _ in out])
    peak = None
    if trace_memory:
        tracemalloc.start()
        clf.predict(requests)
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
    pred = [c for c, _ in clf.predict(test_x)]
    med = statistics.median(times)
    row = {
        "time_median_s": round(med, 4),
        "time_min_s": round(min(times), 4),
        "time_max_s": round(max(times), 4),
        "time_stdev_s": round(statistics.stdev(times), 4) if len(times) > 1 else 0.0,
        "throughput_per_s": round(len(requests) / med),
        "peak_memory_mb": None if peak is None else round(peak, 2),
        "accuracy_test": round(sum(p == y for p, y in zip(pred, test_y)) / len(test_y), 4),
        "same_output_all_runs": all(o == outputs[0] for o in outputs),
    }
    if reference is not None:
        row["agreement_with_baseline"] = round(
            sum(a == b for a, b in zip(outputs[0], reference)) / len(reference), 4)
    return row, outputs[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--json")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    model = train(*load_dataset("train.csv"))
    train_time = time.perf_counter() - t0
    test_x, test_y = load_dataset("test.csv")
    requests = make_requests(args.n)

    report = {"date": datetime.now().isoformat(timespec="seconds"),
              "python": platform.python_version(), "platform": platform.platform(),
              "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
              "n_requests": args.n, "repeats": args.repeats,
              "vocab_size": len(model.vocab), "train_time_s": round(train_time, 4),
              "results": {}, "gpu": "GPU NOT TESTED"}

    variants = [("baseline", BaselineClassifier(model)),
                ("optimized_numpy_batch1", OptimizedClassifier(model, batch_size=1)),
                ("optimized_numpy_batch64", OptimizedClassifier(model, batch_size=64)),
                ("optimized_numpy_batch1024", OptimizedClassifier(model, batch_size=1024))]
    try:
        import torch
        report["torch"] = torch.__version__
        variants.append(("torch_cpu_batch1024",
                         OptimizedClassifier(model, backend="torch", device="cpu")))
        if torch.cuda.is_available():
            report["gpu"] = torch.cuda.get_device_name(0)
            for bs in (1024, 8192):
                variants.append((f"torch_cuda_batch{bs}", OptimizedClassifier(
                    model, batch_size=bs, backend="torch", device="cuda")))
        else:
            report["gpu"] = "GPU NOT TESTED: CUDA-совместимая видеокарта не найдена"
    except Exception as e:  # PyTorch не установлен или не загружается
        report["torch"] = None
        report["gpu"] = f"GPU NOT TESTED: PyTorch недоступен ({type(e).__name__})"

    reference = None
    for name, clf in variants:
        row, out = measure(clf, requests, args.repeats, test_x, test_y, reference,
                           trace_memory=not name.startswith("torch"))
        if reference is None:
            reference = out
        report["results"][name] = row

    base = report["results"]["baseline"]["time_median_s"]
    for row in report["results"].values():
        row["speedup_vs_baseline"] = round(base / row["time_median_s"], 2)

    print(f"Дата: {report['date']}  Python {report['python']}  {report['platform']}")
    print(f"Процессор: {report['cpu']}, ядер: {report['cpu_count']}; PyTorch: {report['torch']}")
    print(f"Заявок: {args.n}, повторов: {args.repeats}, словарь: {report['vocab_size']} признаков, "
          f"обучение: {report['train_time_s']} с")
    print(f"GPU: {report['gpu']}")
    head = f"{'Вариант':<28}{'медиана,с':>10}{'σ,с':>8}{'заявок/с':>10}{'память,МБ':>10}{'точн.':>7}{'совп.':>8}{'стаб.':>6}{'ускор.':>8}"
    print(head)
    for name, r in report["results"].items():
        mem = "-" if r["peak_memory_mb"] is None else r["peak_memory_mb"]
        agree = r.get("agreement_with_baseline", 1.0)
        print(f"{name:<28}{r['time_median_s']:>10}{r['time_stdev_s']:>8}{r['throughput_per_s']:>10}"
              f"{mem:>10}{r['accuracy_test']:>7.2%}{agree:>8.2%}{str(r['same_output_all_runs']):>6}"
              f"{r['speedup_vs_baseline']:>8}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
