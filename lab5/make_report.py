"""Generate the Markdown report from the actual experiment output."""
from pathlib import Path
import json
import csv

ROOT=Path(__file__).resolve().parent
meta=json.loads((ROOT/"results/metrics.json").read_text(encoding="utf-8"))
s=meta["stats"]
models=meta["models"]
lines=[]
def add(*args): lines.extend(args)
add("# Лабораторная работа № 5", "", "## Объяснимый искусственный интеллект: интерпретация моделей машинного обучения", "",
    "**Студент:** Фомин Александр Анатольевич  ", "**Группа:** 932303  ", "**Дата:** 18.12.2026  ",
    "**Вариант:** Wine Quality (согласованная постановка; номер варианта не указан).","",
    "## 1. Цель и задачи","",
    "Обучить и сравнить модели бинарной классификации и регрессии, определить важность признаков и объяснить отдельные прогнозы при помощи PDP, permutation importance, встроенной важности, коэффициентов и приближённых значений Шепли.","",
    "## 2. Исходные данные и предобработка","",
    f"Wine Quality содержит {s['red']} красных и {s['white']} белых вин. 11 физико-химических характеристик дополнены бинарным признаком wine_type (0 — красное, 1 — белое). Целевая переменная quality — экспертная оценка по шкале 0–10. Для классификации класс 1 соответствует quality ≥ 7, класс 0 — quality < 7; для регрессии предсказывается сама оценка. Поле quality исключено из входов.","",
    f"Исходных строк: {s['raw']}; пропусков: {s['missing']}; полных дубликатов удалено: {s['duplicate']}; строк с конфликтующими оценками одинакового входного профиля исключено: {s['conflicting']}; итог: {s['final']}. Удаление дубликатов и конфликтов уменьшает риск утечки между выборками, но меняет частоты объектов.","",
    f"Классы 0/1 после очистки: {s['class_counts']}. Распределение качества: {s['quality_counts']}.",
    f"Разбиение train/validation/test: {s['splits']}; тестовые классы: {s['test_class_counts']}. Разбиение стратифицировано по классу с random_state=42, одинаково для двух задач. Масштабирование StandardScaler обучается внутри Pipeline только на train.","",
    "![Распределение оценок и классов](results/distribution.png)","",
    "Признаки: fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol, wine_type. [Описательная статистика](results/descriptive.csv). Все признаки числовые; wine_type бинарный.","",
    "## 3. Модели и настройка параметров","",
    "Перебор ParameterGrid: максимизация F1 на validation для классификации, минимизация MAE для регрессии. Test используется только после выбора моделей. MLP — две скрытые ReLU-слоя, Adam, раннее останавливание на 15% train, max_iter=350. LogisticRegression: max_iter=1500, стандартный L2, solver по умолчанию. Модели не переобучаются на test.","",
    "| Модель | Лучшие параметры | Validation F1 / MAE | Число конфигураций |","|---|---|---:|---:|")
for m in models:
    add(f"| {m['key']} | {', '.join(f'{k}={v}' for k,v in m['parameters'].items())} | {abs(m['validation']):.4f} | {len(m['trials'])} |")
add("", "## 4. Качество на тестовых данных","", "Положительный класс 1 (quality ≥ 7), порог 0.5; PR-AUC представлен Average Precision.","",
    "| Классификатор | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Матрица ошибок [[TN, FP], [FN, TP]] |","|---|---:|---:|---:|---:|---:|---:|---|")
for m in models:
    if m["task"]=="classification":
        add("| "+m["model"]+" | "+" | ".join(f"{m['metrics'][k]:.4f}" for k in ["accuracy","precision","recall","f1","roc_auc","pr_auc"])+" | "+str(m["confusion"])+" |")
add("", "| Регрессор | MAE (баллы) | RMSE (баллы) | R² |","|---|---:|---:|---:|")
for m in models:
    if m["task"]=="regression":
        add("| "+m["model"]+" | "+" | ".join(f"{m['metrics'][k]:.4f}" for k in ["mae","rmse","r2"])+" |")
bc=max((m for m in models if m["task"]=="classification"),key=lambda m:m["metrics"]["f1"])
br=min((m for m in models if m["task"]=="regression"),key=lambda m:m["metrics"]["mae"])
add("",f"На тесте наибольшая F1 у {bc['model']} ({bc['metrics']['f1']:.4f}), наименьшая MAE у {br['model']} ({br['metrics']['mae']:.4f} балла). Это сравнение полученных моделей, не дополнительный подбор по test. Из-за дисбаланса классов accuracy недостаточна: надо учитывать precision, recall и F1.","",
    "## 5. Глобальные объяснения","",
    "PDP показывает средний прогноз при фиксированном значении признака и неизменных остальных признаках. Использованы три лидера перестановочной важности для каждой модели, 250 тестовых строк и сетка 5–95% квантилей. Permutation importance рассчитана на test с 10 повторениями по F1 или negative MAE, диаграммы показывают среднее и стандартное отклонение. Встроенная важность деревьев — impurity-based, не причинная оценка.","")
for m in models:
    k=m["key"]
    add(f"### {k}","",f"![PDP {k}](results/{k}_pdp.png)","",
        "Изменение среднего прогноза от левого к правому краю: "+"; ".join(f"{p['feature']}: {p['first']:.3f} → {p['last']:.3f} (диапазон {p['minimum']:.3f}–{p['maximum']:.3f})" for p in m["pdp"])+". Знак описывает крайние точки, а не обязательно монотонность.","",
        f"![Важность {k}](results/{k}_importance.png)","",
        "Перестановочная важность: "+", ".join(m["permutation"])+". "+
        ("Встроенная важность: "+", ".join(m["intrinsic"])+"." if m["intrinsic"] else ""),"")
add("### Коэффициенты логистической регрессии","",
    f"Свободный член: {models[0]['intercept']:.5f}. Все признаки стандартизированы; коэффициенты выражены в изменении log-odds на одно стандартное отклонение входа.","",
    "| Признак | Коэффициент | Модуль |","|---|---:|---:|")
with (ROOT/"results/logistic_coefficients.csv").open(encoding="utf-8",newline="") as f:
    coefficients=list(csv.DictReader(f))
for c in coefficients: add(f"| {c['feature']} | {float(c['coefficient']):+.4f} | {float(c['abs_coefficient']):.4f} |")
add("", "Наибольшие коэффициенты: "+"; ".join(f"{c['feature']} — при росте признака log-odds класса 1 {'увеличиваются' if float(c['coefficient'])>0 else 'уменьшаются'}" for c in coefficients[:3])+". При прочих равных; корреляция способна менять знак и величину.","",
    "## 6. SHAP: глобальные и локальные объяснения","",
    "Для классификации объясняется вероятность класса 1 (не log-odds), для регрессии — оценка в баллах. Фон — 16 случайных train-объектов; 80 случайных test-объектов дополнены выбранными локальными примерами. В текущей среде пакет SHAP недоступен: использована собственная интервенционная Monte Carlo оценка значений Шепли по 48 случайным перестановкам, с проверкой аддитивности. При установленном SHAP код поддерживает PermutationExplainer. Это отклонение от предпочтительного TreeExplainer/LinearExplainer и библиотеки SHAP в задании. Сравнение абсолютных вкладов между задачами с разными шкалами некорректно.","")
for m in models:
    k=m["key"]; sh=m["shap"]
    add(f"### {k}","",f"![SHAP Summary {k}](results/{k}_summary.png)","",
        "Топ-5 по среднему |SHAP|: "+", ".join(sh["top"])+f". Максимальная ошибка аддитивности: {sh['max_additivity_error']:.2e}. Метод: {sh['backend']}.","")
    for i,local in enumerate(sh["local"],1):
        add(f"Объект {local['index']} ({'типичный' if i==1 else 'с максимальной ошибкой'}): фактическое значение {local['actual']:.0f}, прогноз {local['prediction']:.4f}, базовое значение {local['base']:.4f}. "+
            "Наибольшие вклады: "+"; ".join(f"{v['feature']}={v['value']:.3g}: {v['shap']:+.4f}" for v in local["strongest"])+".","",
            f"![Force и Waterfall {k} {i}](results/{k}_local{i}.png)","")
add("## 7. Сравнение методов","", "| Модель | SHAP топ-5 | Permutation топ-5 | Impurity топ-5 |","|---|---|---|---|")
for m in models: add(f"| {m['key']} | {', '.join(m['shap']['top'])} | {', '.join(m['permutation'])} | {', '.join(m['intrinsic']) if m['intrinsic'] else '—'} |")
for task in ["classification","regression"]:
    ms=[m for m in models if m["task"]==task]
    common=set.intersection(*(set(m["shap"]["top"]) for m in ms))
    add("",f"У {task}: признаки, присутствующие в SHAP топ-5 всех моделей — {', '.join(sorted(common)) or 'нет'}. Различающиеся позиции показывают модельную зависимость ранжирования.")
add("", "SHAP распределяет вклад в прогноз, permutation измеряет влияние на метрику, impurity показывает вклад в построение деревьев. При корреляции (например, density и residual sugar) ранги могут различаться; PDP и интервенционный SHAP допускают редкие комбинации признаков. Малый фон и приближённые перестановки влияют на стабильность оценок. Локальные вклады описывают конкретный прогноз, а не независимую причинность.","",
    "## 8. Воспроизводимость","",
    "- [Код эксперимента](main.py), [генератор отчёта](make_report.py), [пояснения](CODE_EXPLANATION.md).",
    "- [Численные результаты и полный перебор параметров](results/metrics.json).",
    "- [Индексы разбиения](results/splits.csv).",
    "- Среда: "+", ".join(f"{k}={v}" for k,v in meta["environment"].items())+". TensorFlow/Keras не использован; MLP scikit-learn восстановлены с нуля, так как лабораторная № 1 отсутствует.",
    "- Запуск: python -m pip install -r requirements.txt; python main.py; python make_report.py.",
    "", "## 9. Вывод","",
    f"На Wine Quality решены две задачи семью моделями. По F1 лучше показал себя {bc['model']}, по MAE — {br['model']}. PDP, перестановочная важность, коэффициенты, встроенная важность и значения Шепли дали взаимодополняющие объяснения. Объяснение модели не гарантирует корректности предметных выводов: необходимо учитывать качество прогноза, корреляции, выбор фоновой выборки и малое число перестановок.",
    "", "## Источник данных","",
    "Cortez P., Cerdeira A., Almeida F., Matos T., Reis J. Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems, 47(4), 547–553 (2009). DOI: 10.1016/j.dss.2009.05.016. [Описание набора](winequality.names).")
(ROOT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
