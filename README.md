# SchoolSkills.pro — классификатор заявок на курсы (производственная практика)

Экспериментальная программа для производственной (эксплуатационной) практики,
направление 09.03.03 «Прикладная информатика», профиль «Искусственный интеллект
и большие данные». Объект — образовательный IT-проект SchoolSkills.pro
(ИП Бабенко Г. Н.). Это не платформа и не коммерческий продукт: нет сервера,
базы данных, регистрации и оплаты.

Программа получает текст заявки и определяет направление курса:
**Программирование**, **Дизайн** или **Иностранные языки**. Если знакомых слов
нет — «Не определено» (заявку нужно разобрать вручную).

**Модель** — линейный softmax-классификатор (логистическая регрессия на «мешке
слов»), обучается градиентным спуском на `data/train.csv` (54 заявки, по 18 на
категорию), проверяется на отдельном `data/test.csv` (24 заявки).

| Версия | Где | Как считает ответ модели |
|--------|-----|--------------------------|
| Базовая | `classifier/baseline.py` | Чистый Python: по одной заявке, полный вектор признаков, скалярные произведения циклами |
| Оптимизированная | `classifier/optimized.py` | Пакеты заявок (`batch_size`), одно матричное умножение `X @ W + b` на пакет, векторный softmax, float32 |
| GPU | `classifier/optimized.py`, `backend="torch", device="cuda"` | Те же операции через PyTorch на видеокарте NVIDIA |

## Структура
```
main.py               консольная программа
benchmark.py          замеры: базовая / оптимизированная / пакеты / PyTorch CPU / GPU
classifier/           common.py, model.py (обучение), baseline.py, optimized.py
data/                 train.csv, test.csv (UTF-8)
tests/                автоматические тесты unittest
results/              фактические логи: run_log.txt, run_log_repeat.txt, profile_log.txt, benchmark.json
requirements.txt      numpy
requirements-gpu.txt  numpy + torch (необязательно)
TEST_RESULTS.md       результаты тестирования и замеров
```

## Запуск на Windows 11 (PowerShell)
Нужен Python 3.10+ (https://www.python.org/downloads/, отметьте «Add python.exe to PATH»).
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1      # если запрещено: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -r requirements.txt

python main.py "Хочу научиться программировать на Python"
python main.py --version baseline "Курс английского для школьника"
python main.py                    # интерактивный режим, пустая строка — выход

python -m unittest discover -s tests -v
python benchmark.py --n 20000 --repeats 5 --json results\benchmark.json
```
Если русские буквы отображаются неправильно: `chcp 65001`.

## GPU (видеокарта NVIDIA)
1. Установите PyTorch с CUDA командой с https://pytorch.org/get-started/locally/.
2. Проверьте: `python -c "import torch; print(torch.cuda.is_available())"` → `True`.
3. Запустите `python benchmark.py --n 200000 --repeats 5` — в таблице появятся строки
   `torch_cuda_batch1024` и `torch_cuda_batch8192`; `python main.py --version gpu "текст"`.

Без видеокарты программа не подменяет GPU процессором, а пишет
**GPU NOT TESTED**. В среде, где выполнялась практика, видеокарты не было,
поэтому GPU-замеров нет (см. `TEST_RESULTS.md`).
