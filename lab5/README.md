# Лабораторная работа № 5

## Объяснимый искусственный интеллект: интерпретация моделей машинного обучения

**Студент:** Фомин Александр Анатольевич  
**Группа:** 932303  
**Дата:** 18.12.2026  
**Вариант:** Wine Quality (согласованная постановка; номер варианта не указан).

## 1. Цель и задачи

Обучить и сравнить модели бинарной классификации и регрессии, определить важность признаков и объяснить отдельные прогнозы при помощи PDP, permutation importance, встроенной важности, коэффициентов и приближённых значений Шепли.

## 2. Исходные данные и предобработка

Wine Quality содержит 1599 красных и 4898 белых вин. 11 физико-химических характеристик дополнены бинарным признаком wine_type (0 — красное, 1 — белое). Целевая переменная quality — экспертная оценка по шкале 0–10. Для классификации класс 1 соответствует quality ≥ 7, класс 0 — quality < 7; для регрессии предсказывается сама оценка. Поле quality исключено из входов.

Исходных строк: 6497; пропусков: 0; полных дубликатов удалено: 1177; строк с конфликтующими оценками одинакового входного профиля исключено: 0; итог: 5320. Удаление дубликатов и конфликтов уменьшает риск утечки между выборками, но меняет частоты объектов.

Классы 0/1 после очистки: {'0': 4311, '1': 1009}. Распределение качества: {'3': 30, '4': 206, '5': 1752, '6': 2323, '7': 856, '8': 148, '9': 5}.
Разбиение train/validation/test: {'train': 3192, 'validation': 1064, 'test': 1064}; тестовые классы: {'0': 862, '1': 202}. Разбиение стратифицировано по классу с random_state=42, одинаково для двух задач. Масштабирование StandardScaler обучается внутри Pipeline только на train.

![Распределение оценок и классов](results/distribution.png)

Признаки: fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol, wine_type. [Описательная статистика](results/descriptive.csv). Все признаки числовые; wine_type бинарный.

## 3. Модели и настройка параметров

Перебор ParameterGrid: максимизация F1 на validation для классификации, минимизация MAE для регрессии. Test используется только после выбора моделей. MLP — две скрытые ReLU-слоя, Adam, раннее останавливание на 15% train, max_iter=350. LogisticRegression: max_iter=1500, стандартный L2, solver по умолчанию. Модели не переобучаются на test.

| Модель | Лучшие параметры | Validation F1 / MAE | Число конфигураций |
|---|---|---:|---:|
| cla_logistic | C=0.1, class_weight=balanced | 0.5473 | 6 |
| cla_rf | class_weight=balanced, max_depth=None, min_samples_leaf=2, n_estimators=180 | 0.5919 | 8 |
| cla_gb | learning_rate=0.1, max_depth=3, n_estimators=100 | 0.4843 | 8 |
| cla_mlp | alpha=0.01, hidden_layer_sizes=[32, 16], learning_rate_init=0.001 | 0.4773 | 4 |
| reg_rf | max_depth=None, min_samples_leaf=2, n_estimators=180 | 0.5313 | 8 |
| reg_gb | learning_rate=0.1, max_depth=2, n_estimators=160 | 0.5489 | 8 |
| reg_mlp | alpha=0.001, hidden_layer_sizes=[32, 16], learning_rate_init=0.001 | 0.5473 | 4 |

## 4. Качество на тестовых данных

Положительный класс 1 (quality ≥ 7), порог 0.5; PR-AUC представлен Average Precision.

| Классификатор | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Матрица ошибок [[TN, FP], [FN, TP]] |
|---|---:|---:|---:|---:|---:|---:|---|
| logistic | 0.7209 | 0.3861 | 0.7970 | 0.5202 | 0.8227 | 0.5133 | [[606, 256], [41, 161]] |
| rf | 0.8280 | 0.5391 | 0.6485 | 0.5888 | 0.8551 | 0.5781 | [[750, 112], [71, 131]] |
| gb | 0.8271 | 0.5804 | 0.3218 | 0.4140 | 0.8329 | 0.5011 | [[815, 47], [137, 65]] |
| mlp | 0.8318 | 0.5906 | 0.3713 | 0.4559 | 0.8393 | 0.5634 | [[810, 52], [127, 75]] |

| Регрессор | MAE (баллы) | RMSE (баллы) | R² |
|---|---:|---:|---:|
| rf | 0.5129 | 0.6660 | 0.4056 |
| gb | 0.5267 | 0.6792 | 0.3819 |
| mlp | 0.5300 | 0.6841 | 0.3730 |

На тесте наибольшая F1 у rf (0.5888), наименьшая MAE у rf (0.5129 балла). Это сравнение полученных моделей, не дополнительный подбор по test. Из-за дисбаланса классов accuracy недостаточна: надо учитывать precision, recall и F1.

## 5. Глобальные объяснения

PDP показывает средний прогноз при фиксированном значении признака и неизменных остальных признаках. Использованы три лидера перестановочной важности для каждой модели, 250 тестовых строк и сетка 5–95% квантилей. Permutation importance рассчитана на test с 10 повторениями по F1 или negative MAE, диаграммы показывают среднее и стандартное отклонение. Встроенная важность деревьев — impurity-based, не причинная оценка.

### cla_logistic

![PDP cla_logistic](results/cla_logistic_pdp.png)

Изменение среднего прогноза от левого к правому краю: density: 0.662 → 0.167 (диапазон 0.167–0.662); alcohol: 0.219 → 0.653 (диапазон 0.219–0.653); fixed acidity: 0.283 → 0.613 (диапазон 0.283–0.613). Знак описывает крайние точки, а не обязательно монотонность.

![Важность cla_logistic](results/cla_logistic_importance.png)

Перестановочная важность: density, alcohol, fixed acidity, residual sugar, pH. 

### cla_rf

![PDP cla_rf](results/cla_rf_pdp.png)

Изменение среднего прогноза от левого к правому краю: alcohol: 0.149 → 0.497 (диапазон 0.149–0.497); density: 0.360 → 0.238 (диапазон 0.233–0.360); chlorides: 0.322 → 0.229 (диапазон 0.229–0.322). Знак описывает крайние точки, а не обязательно монотонность.

![Важность cla_rf](results/cla_rf_importance.png)

Перестановочная важность: alcohol, density, chlorides, volatile acidity, total sulfur dioxide. Встроенная важность: alcohol, density, chlorides, volatile acidity, total sulfur dioxide.

### cla_gb

![PDP cla_gb](results/cla_gb_pdp.png)

Изменение среднего прогноза от левого к правому краю: alcohol: 0.071 → 0.404 (диапазон 0.071–0.404); chlorides: 0.208 → 0.161 (диапазон 0.159–0.208); total sulfur dioxide: 0.240 → 0.124 (диапазон 0.124–0.240). Знак описывает крайние точки, а не обязательно монотонность.

![Важность cla_gb](results/cla_gb_importance.png)

Перестановочная важность: alcohol, chlorides, total sulfur dioxide, density, pH. Встроенная важность: alcohol, volatile acidity, free sulfur dioxide, total sulfur dioxide, sulphates.

### cla_mlp

![PDP cla_mlp](results/cla_mlp_pdp.png)

Изменение среднего прогноза от левого к правому краю: alcohol: 0.062 → 0.381 (диапазон 0.062–0.381); density: 0.316 → 0.058 (диапазон 0.058–0.316); free sulfur dioxide: 0.125 → 0.239 (диапазон 0.125–0.239). Знак описывает крайние точки, а не обязательно монотонность.

![Важность cla_mlp](results/cla_mlp_importance.png)

Перестановочная важность: alcohol, density, free sulfur dioxide, chlorides, pH. 

### reg_rf

![PDP reg_rf](results/reg_rf_pdp.png)

Изменение среднего прогноза от левого к правому краю: alcohol: 5.474 → 6.476 (диапазон 5.470–6.476); volatile acidity: 6.004 → 5.507 (диапазон 5.507–6.004); free sulfur dioxide: 5.439 → 5.955 (диапазон 5.439–5.955). Знак описывает крайние точки, а не обязательно монотонность.

![Важность reg_rf](results/reg_rf_importance.png)

Перестановочная важность: alcohol, volatile acidity, free sulfur dioxide, sulphates, total sulfur dioxide. Встроенная важность: alcohol, volatile acidity, free sulfur dioxide, total sulfur dioxide, sulphates.

### reg_gb

![PDP reg_gb](results/reg_gb_pdp.png)

Изменение среднего прогноза от левого к правому краю: alcohol: 5.475 → 6.470 (диапазон 5.475–6.470); volatile acidity: 6.062 → 5.544 (диапазон 5.544–6.062); free sulfur dioxide: 5.229 → 5.908 (диапазон 5.229–5.908). Знак описывает крайние точки, а не обязательно монотонность.

![Важность reg_gb](results/reg_gb_importance.png)

Перестановочная важность: alcohol, volatile acidity, free sulfur dioxide, total sulfur dioxide, sulphates. Встроенная важность: alcohol, volatile acidity, free sulfur dioxide, total sulfur dioxide, sulphates.

### reg_mlp

![PDP reg_mlp](results/reg_mlp_pdp.png)

Изменение среднего прогноза от левого к правому краю: density: 6.594 → 5.157 (диапазон 5.157–6.594); residual sugar: 5.538 → 6.514 (диапазон 5.538–6.514); wine_type: 5.543 → 5.642 (диапазон 5.543–5.642). Знак описывает крайние точки, а не обязательно монотонность.

![Важность reg_mlp](results/reg_mlp_importance.png)

Перестановочная важность: density, residual sugar, wine_type, volatile acidity, sulphates. 

### Коэффициенты логистической регрессии

Свободный член: -0.63068. Все признаки стандартизированы; коэффициенты выражены в изменении log-odds на одно стандартное отклонение входа.

| Признак | Коэффициент | Модуль |
|---|---:|---:|
| density | -0.9691 | 0.9691 |
| alcohol | +0.7361 | 0.7361 |
| residual sugar | +0.6368 | 0.6368 |
| fixed acidity | +0.5991 | 0.5991 |
| volatile acidity | -0.5869 | 0.5869 |
| total sulfur dioxide | -0.4110 | 0.4110 |
| pH | +0.3912 | 0.3912 |
| chlorides | -0.3390 | 0.3390 |
| sulphates | +0.3104 | 0.3104 |
| free sulfur dioxide | +0.3059 | 0.3059 |
| wine_type | -0.1426 | 0.1426 |
| citric acid | +0.0187 | 0.0187 |

Наибольшие коэффициенты: density — при росте признака log-odds класса 1 уменьшаются; alcohol — при росте признака log-odds класса 1 увеличиваются; residual sugar — при росте признака log-odds класса 1 увеличиваются. При прочих равных; корреляция способна менять знак и величину.

## 6. SHAP: глобальные и локальные объяснения

Для классификации объясняется вероятность класса 1 (не log-odds), для регрессии — оценка в баллах. Фон — 16 случайных train-объектов; 80 случайных test-объектов дополнены выбранными локальными примерами. В текущей среде пакет SHAP недоступен: использована собственная интервенционная Monte Carlo оценка значений Шепли по 48 случайным перестановкам, с проверкой аддитивности. При установленном SHAP код поддерживает PermutationExplainer. Это отклонение от предпочтительного TreeExplainer/LinearExplainer и библиотеки SHAP в задании. Сравнение абсолютных вкладов между задачами с разными шкалами некорректно.

### cla_logistic

![SHAP Summary cla_logistic](results/cla_logistic_summary.png)

Топ-5 по среднему |SHAP|: density, alcohol, fixed acidity, residual sugar, volatile acidity. Максимальная ошибка аддитивности: 2.22e-16. Метод: Monte Carlo permutation Shapley (48 paths).

Объект 1632 (типичный): фактическое значение 0, прогноз 0.2909, базовое значение 0.3890. Наибольшие вклады: alcohol=9: -0.1705; fixed acidity=6.2: -0.1108; volatile acidity=0.12: +0.1082.

![Force и Waterfall cla_logistic 1](results/cla_logistic_local1.png)

### cla_rf

![SHAP Summary cla_rf](results/cla_rf_summary.png)

Топ-5 по среднему |SHAP|: alcohol, density, volatile acidity, sulphates, free sulfur dioxide. Максимальная ошибка аддитивности: 1.11e-16. Метод: Monte Carlo permutation Shapley (48 paths).

Объект 1579 (типичный): фактическое значение 0, прогноз 0.2254, базовое значение 0.3277. Наибольшие вклады: citric acid=0.09: -0.0527; alcohol=11.3: +0.0495; volatile acidity=0.56: -0.0410.

![Force и Waterfall cla_rf 1](results/cla_rf_local1.png)

### cla_gb

![SHAP Summary cla_gb](results/cla_gb_summary.png)

Топ-5 по среднему |SHAP|: alcohol, free sulfur dioxide, volatile acidity, total sulfur dioxide, sulphates. Максимальная ошибка аддитивности: 1.11e-16. Метод: Monte Carlo permutation Shapley (48 paths).

Объект 6443 (типичный): фактическое значение 0, прогноз 0.1162, базовое значение 0.1909. Наибольшие вклады: alcohol=11.9: +0.1092; total sulfur dioxide=180: -0.0888; density=0.989: +0.0689.

![Force и Waterfall cla_gb 1](results/cla_gb_local1.png)

### cla_mlp

![SHAP Summary cla_mlp](results/cla_mlp_summary.png)

Топ-5 по среднему |SHAP|: alcohol, density, residual sugar, fixed acidity, volatile acidity. Максимальная ошибка аддитивности: 1.11e-16. Метод: Monte Carlo permutation Shapley (48 paths).

Объект 3854 (типичный): фактическое значение 0, прогноз 0.1214, базовое значение 0.2052. Наибольшие вклады: alcohol=10: -0.0594; residual sugar=1.6: -0.0479; volatile acidity=0.21: +0.0236.

![Force и Waterfall cla_mlp 1](results/cla_mlp_local1.png)

Объект 2775 (с максимальной ошибкой): фактическое значение 1, прогноз 0.0138, базовое значение 0.2052. Наибольшие вклады: alcohol=9.4: -0.0819; density=0.998: -0.0803; residual sugar=11.1: +0.0460.

![Force и Waterfall cla_mlp 2](results/cla_mlp_local2.png)

### reg_rf

![SHAP Summary reg_rf](results/reg_rf_summary.png)

Топ-5 по среднему |SHAP|: alcohol, volatile acidity, free sulfur dioxide, sulphates, total sulfur dioxide. Максимальная ошибка аддитивности: 0.00e+00. Метод: Monte Carlo permutation Shapley (48 paths).

Объект 5993 (типичный): фактическое значение 6, прогноз 5.5872, базовое значение 5.9087. Наибольшие вклады: alcohol=10.8: -0.2041; volatile acidity=0.2: +0.1478; sulphates=0.35: -0.1214.

![Force и Waterfall reg_rf 1](results/reg_rf_local1.png)

### reg_gb

![SHAP Summary reg_gb](results/reg_gb_summary.png)

Топ-5 по среднему |SHAP|: alcohol, volatile acidity, free sulfur dioxide, total sulfur dioxide, sulphates. Максимальная ошибка аддитивности: 1.78e-15. Метод: Monte Carlo permutation Shapley (48 paths).

Объект 1765 (типичный): фактическое значение 6, прогноз 5.5675, базовое значение 5.8300. Наибольшие вклады: alcohol=9.6: -0.2477; total sulfur dioxide=197: -0.1620; free sulfur dioxide=39: +0.0887.

![Force и Waterfall reg_gb 1](results/reg_gb_local1.png)

### reg_mlp

![SHAP Summary reg_mlp](results/reg_mlp_summary.png)

Топ-5 по среднему |SHAP|: density, residual sugar, volatile acidity, free sulfur dioxide, total sulfur dioxide. Максимальная ошибка аддитивности: 1.33e-15. Метод: Monte Carlo permutation Shapley (48 paths).

Объект 493 (типичный): фактическое значение 6, прогноз 5.5636, базовое значение 5.8859. Наибольшие вклады: volatile acidity=0.69: -0.6045; density=1: -0.5251; wine_type=0: +0.4425.

![Force и Waterfall reg_mlp 1](results/reg_mlp_local1.png)

Объект 652 (с максимальной ошибкой): фактическое значение 5, прогноз 8.1911, базовое значение 5.8859. Наибольшие вклады: alcohol=14.9: +1.7204; wine_type=0: +0.4052; citric acid=0.65: +0.3138.

![Force и Waterfall reg_mlp 2](results/reg_mlp_local2.png)

## 7. Сравнение методов

| Модель | SHAP топ-5 | Permutation топ-5 | Impurity топ-5 |
|---|---|---|---|
| cla_logistic | density, alcohol, fixed acidity, residual sugar, volatile acidity | density, alcohol, fixed acidity, residual sugar, pH | — |
| cla_rf | alcohol, density, volatile acidity, sulphates, free sulfur dioxide | alcohol, density, chlorides, volatile acidity, total sulfur dioxide | alcohol, density, chlorides, volatile acidity, total sulfur dioxide |
| cla_gb | alcohol, free sulfur dioxide, volatile acidity, total sulfur dioxide, sulphates | alcohol, chlorides, total sulfur dioxide, density, pH | alcohol, volatile acidity, free sulfur dioxide, total sulfur dioxide, sulphates |
| cla_mlp | alcohol, density, residual sugar, fixed acidity, volatile acidity | alcohol, density, free sulfur dioxide, chlorides, pH | — |
| reg_rf | alcohol, volatile acidity, free sulfur dioxide, sulphates, total sulfur dioxide | alcohol, volatile acidity, free sulfur dioxide, sulphates, total sulfur dioxide | alcohol, volatile acidity, free sulfur dioxide, total sulfur dioxide, sulphates |
| reg_gb | alcohol, volatile acidity, free sulfur dioxide, total sulfur dioxide, sulphates | alcohol, volatile acidity, free sulfur dioxide, total sulfur dioxide, sulphates | alcohol, volatile acidity, free sulfur dioxide, total sulfur dioxide, sulphates |
| reg_mlp | density, residual sugar, volatile acidity, free sulfur dioxide, total sulfur dioxide | density, residual sugar, wine_type, volatile acidity, sulphates | — |

У classification: признаки, присутствующие в SHAP топ-5 всех моделей — alcohol, volatile acidity. Различающиеся позиции показывают модельную зависимость ранжирования.

У regression: признаки, присутствующие в SHAP топ-5 всех моделей — free sulfur dioxide, total sulfur dioxide, volatile acidity. Различающиеся позиции показывают модельную зависимость ранжирования.

SHAP распределяет вклад в прогноз, permutation измеряет влияние на метрику, impurity показывает вклад в построение деревьев. При корреляции (например, density и residual sugar) ранги могут различаться; PDP и интервенционный SHAP допускают редкие комбинации признаков. Малый фон и приближённые перестановки влияют на стабильность оценок. Локальные вклады описывают конкретный прогноз, а не независимую причинность.

## 8. Воспроизводимость

- [Код эксперимента](main.py), [генератор отчёта](make_report.py), [пояснения](CODE_EXPLANATION.md).
- [Численные результаты и полный перебор параметров](results/metrics.json).
- [Индексы разбиения](results/splits.csv).
- Среда: python=3.14.5, sklearn=1.10.0, numpy=2.4.6, pandas=3.1.0, matplotlib=3.10.9, platform=Windows-11-10.0.26300-SP0. TensorFlow/Keras не использован; MLP scikit-learn восстановлены с нуля, так как лабораторная № 1 отсутствует.
- Запуск: python -m pip install -r requirements.txt; python main.py; python make_report.py.

## 9. Вывод

На Wine Quality решены две задачи семью моделями. По F1 лучше показал себя rf, по MAE — rf. PDP, перестановочная важность, коэффициенты, встроенная важность и значения Шепли дали взаимодополняющие объяснения. Объяснение модели не гарантирует корректности предметных выводов: необходимо учитывать качество прогноза, корреляции, выбор фоновой выборки и малое число перестановок.

## Источник данных

Cortez P., Cerdeira A., Almeida F., Matos T., Reis J. Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems, 47(4), 547–553 (2009). DOI: 10.1016/j.dss.2009.05.016. [Описание набора](winequality.names).
