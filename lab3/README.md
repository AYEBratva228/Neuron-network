# Лабораторная работа № 3. CNN и перенос обучения

Вариант 3/8 определён по трём папкам в предоставленном архиве PlantVillage. Порядок меток задан в [чек-листе](lab3-requirements.md). Ход экспериментов и фактические результаты приведены в [отчёте](report.md).

## Воспроизведение

Команды выполняются из папки `lab3`. Требуются Python 3.11–3.13 и [uv](https://docs.astral.sh/uv/). Первый запуск с переносом обучения скачивает веса ImageNet из torchvision.

```powershell
uv venv --python 3.13
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt
.venv/Scripts/python.exe train.py --device cuda
```

Для компьютера без GPU используйте индекс `https://download.pytorch.org/whl/cpu` и `--device cpu`. Индекс колёс и команды установки описаны в [архиве выпусков PyTorch](https://pytorch.org/get-started/previous-versions/). Размер пакета по умолчанию 32. При необходимости уменьшите его с помощью `--batch-size`. Для другого расположения архива укажите `--data <путь>`. CSV и графики записываются в `results/`, чекпойнты в `weights/`. Для отдельного прогона используйте `--output` и `--weights` с новыми путями.

В `archive (1)/PlantVillage/` должны быть папки `Pepper__bell___Bacterial_spot`, `Potato___healthy` и `Pepper__bell___healthy`. Датасет и веса исключены из Git. Источник данных указан в [чек-листе](lab3-requirements.md).

## Файлы

- `data_pipeline.py` проверяет изображения, объединяет точные и потенциальные близкие копии, формирует и сохраняет разбиение и иллюстрации.
- `train.py` реализует четыре конфигурации CNN, выбранную CNN с аугментацией, замороженную MobileNetV3-Small и fine-tuning. В итоговой оценке используются чекпойнты лучших валидационных эпох.
- `predict.py` загружает чекпойнт и выводит класс и оценки модели для одного изображения.
- `results/splits.csv`, `results/environment.json` и `results/experiments.csv` фиксируют разбиение, среду и настройки. Из `results/selection.json` можно узнать имена выбранных чекпойнтов.

Запуск инференса на своём изображении после обучения.

```powershell
.venv/Scripts/python.exe predict.py weights/mobilenet_frozen.pt "путь/к/изображению.jpg"
```
