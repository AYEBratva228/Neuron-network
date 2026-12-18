# Лабораторная работа № 1. Полносвязные нейронные сети

Нечётный вариант. В проекте сравниваются архитектуры MLP и базовые модели для бинарной классификации диабета, классификации физической подготовки и регрессии качества белого вина.

## Запуск в Windows

Используйте Python 3.13 и `uv`. Поместите следующие файлы в папку `data/raw`, сохранив их имена.

| Файл | Источник |
| --- | --- |
| `diabetes_012_health_indicators_BRFSS2015.csv` | [Diabetes Health Indicators](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) |
| `bodyPerformance.csv` | [Body Performance](https://www.kaggle.com/datasets/kukuroo3/body-performance-data) |
| `winequality-white.csv` | [Wine Quality, UCI](https://archive.ics.uci.edu/dataset/186/wine%2Bquality) |

Из корня проекта выполните:

```powershell
uv sync --locked
uv run --locked python prepare_data.py
uv run --locked python train_models.py
```

Скрипты создают обработанные данные в `data/processed` и сохраняют веса, метрики и графики в `results`. В этой папке репозитория также сохранены исходные CSV, подготовленные массивы и веса. Готовое окружение Windows находится в папке .venv. Большой файл torch_cpu.dll хранится через Git LFS.

В [отчёте](report.md) приведены методика и полные таблицы. Для защиты есть [презентация PowerPoint](deliverables/ПРЕЗЕНТАЦИЯ_ЗАЩИТА_ЛАБ1.pptx). Метрики и графики последнего эксперимента доступны в [results](results/).

## Окружение

Команды выше выполняются из папки lab1. uv sync --locked создаёт .venv с версиями зависимостей из uv.lock. Установленное окружение Python 3.13 для Windows x64 находится в .venv. Инструкции приведены в [ОКРУЖЕНИЕ.md](ОКРУЖЕНИЕ.md).
