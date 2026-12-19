"""Generate GitHub README.md from actual experimental results and plots."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
METHODS=['MDS','Isomap','LLE','t-SNE','UMAP']
CLASSES=['No diabetes','Prediabetes','Diabetes']

def read(name):
    return pd.read_csv(RESULTS/name)

def table(frame,cols=None,digits=3):
    if cols: frame=frame[list(cols)].rename(columns=cols)
    def cell(x):
        if pd.isna(x): return '—'
        if isinstance(x,float): x=f'{x:.{digits}f}'
        return str(x).replace('|','\\|').replace('\n',' ')
    rows=[list(frame.columns),['---']*len(frame.columns),*frame.itertuples(index=False,name=None)]
    return '\n'.join('| '+' | '.join(map(cell,r))+' |' for r in rows)

def fig(filename,caption):
    assert (RESULTS/filename).is_file(), filename
    return f'![{caption}](results/{filename})\n\n*{caption}.*'

def composition(comp,method,dim):
    rows=[]
    for (k,c),g in comp[(comp.method==method)&(comp.dimension==dim)].groupby(['k','cluster']):
        row={'K':int(k),'Кластер':int(c),'Размер':int(g.cluster_size.iloc[0])}
        for cls in CLASSES:
            r=g[g['class']==cls].iloc[0]; row[cls]=f'{int(r["count"])} ({r.percent_within_cluster:.1f}%)'
        rows.append(row)
    return table(pd.DataFrame(rows))

def main():
    m=json.loads((RESULTS/'data_summary.json').read_text(encoding='utf-8'))
    conf=read('embedding_configs.csv'); cl=read('clustering_metrics.csv'); cp=read('cluster_composition.csv')
    clf=read('classification_metrics.csv'); pc=read('classification_per_class.csv'); cmp=read('comparison.csv')
    sel=conf[conf.selected.astype(str).str.lower().eq('true')]
    b2=sel[sel.dimension==2].sort_values('trustworthiness',ascending=False).iloc[0]
    b3=sel[sel.dimension==3].sort_values('trustworthiness',ascending=False).iloc[0]
    ba=cl.loc[cl.ARI.idxmax()]; bn=cl.loc[cl.NMI.idxmax()]; bs=cl.loc[cl.silhouette.idxmax()]; bc=clf.loc[clf.f1_macro.idxmax()]
    sections=[]
    def add(s): sections.append(s.strip())
    add('''# Лабораторная работа № 4

## Снижение размерности признакового пространства методами обучения многообразию

**Студент:** Козлов А.А., Фомин А.А.  
**Группа:** 932303

## 1. Цель работы

Получить практические навыки снижения размерности признакового пространства, визуализации многомерных данных, анализа структуры классов, кластеризации и классификации на двумерных вложениях. Применить MDS, Isomap, LLE, t-SNE и UMAP в 2D и 3D, сравнить параметры, провести кластеризацию K-means и обучить Decision Tree и Random Forest.''')
    add(f'''## 2. Исходные данные и предварительная обработка

Использован [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset), опубликованный Alex Teboul на основе опроса BRFSS 2015. Файл [diabetes_012_health_indicators_BRFSS2015.csv](diabetes_012_health_indicators_BRFSS2015.csv) содержит {m['raw_rows']} анкет и {m['raw_columns']} столбца. Целевая переменная `Diabetes_012`: 0 — нет диабета (в исходной группировке включает случаи диабета только при беременности), 1 — предиабет, 2 — диабет. Это ответы респондентов, а не клиническая диагностика.

Выбраны {m['feature_count']} количественных и порядковых признаков, исключены целевая переменная и бинарные категориальные признаки:

| Признак | Значение | Тип |
| --- | --- | --- |
| BMI | Индекс массы тела | Числовой, округлённый |
| MentHlth | Число дней плохого психического самочувствия за последние 30 дней | Дискретный количественный |
| PhysHlth | Число дней плохого физического самочувствия за последние 30 дней | Дискретный количественный |
| GenHlth | Самооценка общего здоровья (1–5) | Порядковый |
| Age | Возрастная группа (1–13) | Порядковый |
| Education | Уровень образования (1–6) | Порядковый |
| Income | Группа дохода (1–8) | Порядковый |

**Методическое ограничение:** данный набор не содержит шести непрерывных признаков; четыре из выбранных переменных являются порядковыми кодами. Использование их стандартизированных числовых значений и евклидова расстояния — допущение. Набор выбран отдельно от лабораторной № 1.

### Проверка данных

- Некорректных строк, пропусков или бесконечных значений: {m['missing_or_invalid_rows']}.
- Полных дубликатов исходных записей: {m['raw_duplicate_rows']} (идентификаторов в файле нет).
- Удалено повторяющихся профилей по отобранным признакам: {m['duplicate_feature_profiles_removed']}.
- Строк с противоречивой меткой на одинаковом профиле: {m['conflicting_label_rows']}.
- Осталось уникальных непротиворечивых профилей: {m['unique_rows']}.
- Для вычислительно затратных методов (особенно MDS) сформирована воспроизводимая стратифицированная подвыборка: {m['sample_per_class']} профилей каждого класса, всего {m['analysis_rows']}. Отбор без возвращения и перемешивание с random_state=42.

Удаление повторяющихся векторов исключает совпадение одинакового профиля в train и test. Исключение неоднозначных профилей и равное представительство классов существенно меняют распределение выборки и могут облегчить разделение; результаты не оценивают качество на всей популяции BRFSS.

### Баланс классов''')
    add(table(read('class_balance.csv'),{'class':'Класс','raw':'Исходных записей','unique':'Уникальных профилей','sample':'В эксперименте'}))
    add(f'''### Описательная статистика

Описательная статистика рассчитана на подвыборке. Выбросы проверены по правилу 1,5 IQR, отмечено значений: {m['iqr_flagged_cells']}. На порядковых и дискретных шкалах IQR является только индикатором; редкие валидные значения оставлены без усечения. Признаки стандартизированы с помощью `StandardScaler`: z=(x−μ)/σ. Метки классов в стандартизации не используются. Зафиксирован `random_state={m['random_state']}`.''')
    add(table(read('descriptive_statistics.csv'),{'feature':'Признак','mean':'Среднее','std':'Ст. отклонение','min':'Мин.','max':'Макс.','IQR_flags':'IQR','missing_raw':'Пропуски'},2))
    add('### Высокие корреляции (|r| ≥ 0,8)')
    add(table(read('strong_correlations.csv'),{'feature_1':'Признак 1','feature_2':'Признак 2','pearson_r':'r'}))
    add(fig('correlation.png','Матрица корреляций Пирсона на исследуемой подвыборке'))
    add('''## 3. Снижение размерности

Для каждого из пяти методов выполнены две конфигурации отдельно в 2D и 3D (всего 20 запусков). Итоговое вложение выбиралось по максимальному `trustworthiness` при 10 соседях, без использования меток классов. При равенстве оставлялась первая конфигурация. Значение trustworthiness близкое к 1 означает лучшее сохранение локальных соседств. Для MDS дополнительно рассчитан нормированный stress: меньшее значение соответствует лучшему сохранению расстояний.

### Исследованные параметры''')
    conf['selected']=conf.selected.map(lambda x:'да' if str(x).lower()=='true' else 'нет')
    add(table(conf,{'method':'Метод','dimension':'D','configuration':'Конфигурация','parameters':'Параметры','trustworthiness':'Trustworthiness','normalized_stress':'Stress','selected':'Выбрана'}))
    add('### Итоговые конфигурации')
    add(table(sel,{'method':'Метод','dimension':'D','configuration':'Конфигурация','parameters':'Параметры','trustworthiness':'Trustworthiness','normalized_stress':'Stress'}))
    add('''Параметры выбирались на одной и той же выборке, чтобы сравнить влияние числа итераций и инициализаций MDS, числа соседей Isomap и LLE, perplexity t-SNE и параметров локальности UMAP. Критерий выбора — сохранение соседства, а не метки классов.

### Визуализация 2D и 3D

Цветовая маркировка одинакова: синий — нет диабета, оранжевый — предиабет, красный — диабет. Координаты не являются физическими величинами.''')
    ideas={'MDS':'Сохраняет попарные расстояния.','Isomap':'Аппроксимирует геодезические расстояния по графу соседства.','LLE':'Сохраняет локальные линейные связи.','t-SNE':'Сохраняет вероятностные локальные сходства; расстояния между далёкими группами не следует трактовать буквально.','UMAP':'Строит граф локальных соседств и оптимизирует низкоразмерное представление.'}
    for method in METHODS:
        add(f'#### {method}\n\n{ideas[method]}')
        for dim in [2,3]: add(fig(f'embedding_{method}_{dim}D.png',f'{method} — {dim}D, цвет исходного класса'))
    add(fig('compare_trustworthiness.png','Сопоставление сохранения локальных соседств'))
    add(f'''Лучшее сохранение соседств в 2D у {b2.method} ({b2.trustworthiness:.3f}), в 3D у {b3.method} ({b3.trustworthiness:.3f}). Видимое разделение не доказывает превосходство по классификации; ниже это дополнительно проверяется метриками кластеризации и классификации.''')
    add('''**Визуальное сравнение текущего запуска.** На MDS, Isomap и LLE виден градиент: точки без диабета чаще сосредоточены в одной части карты, однако три класса сильно перекрываются. t-SNE 2D выявляет локальные подгруппы, включая область с преобладанием синего класса, но предиабет и диабет перемешаны. UMAP показывает вытянутые участки и ветви, которые также содержат разные классы. На 3D-представлениях сохраняется перекрытие. Для исследования локальной структуры предпочтителен t-SNE, но ни одно из вложений визуально не обеспечивает полного разделения исходных классов.''')
    add('''## 4. Кластеризация K-means

K-means применён независимо к каждому из 10 итоговых вложений при K=3, 4, 5, 6 (40 экспериментов), n_init=20, random_state=42. Исходные метки не подаются алгоритму. Silhouette измеряет геометрическую компактность и разделение кластеров; ARI и NMI — согласованность кластеров с исходными классами. Inertia — сумма квадратов расстояний до центров; её абсолютные значения между разномасштабными вложениями несопоставимы.''')
    add(table(cl,{'method':'Метод','dimension':'D','k':'K','silhouette':'Silhouette','ARI':'ARI','NMI':'NMI','inertia':'Inertia'}))
    add(fig('compare_ARI.png','ARI для каждого метода, размерности и K'))
    add(f'''Максимальный ARI = {ba.ARI:.3f} получен на {ba.method} {int(ba.dimension)}D при K={int(ba.k)}; максимальный NMI = {bn.NMI:.3f} на {bn.method} {int(bn.dimension)}D при K={int(bn.k)}. Максимальный Silhouette = {bs.silhouette:.3f} на {bs.method} {int(bs.dimension)}D при K={int(bs.k)}, соответствующий ARI составляет {bs.ARI:.3f}. Геометрически отделимые группы не обязательно совпадают с классами.

### Визуализация и состав кластеров

В таблицах указано число объектов и в скобках процент внутри кластера. Процент = число объектов класса в кластере / размер кластера × 100%.''')
    for method in METHODS:
        for dim in [2,3]:
            add(f'#### {method} {dim}D')
            add(fig(f'clusters_{method}_{dim}D.png',f'{method} {dim}D: четыре варианта K-means'))
            add(composition(cp,method,dim))
    add(f'''## 5. Классификация на двумерных вложениях

На каждой из пяти 2D-карт обучены Decision Tree и Random Forest. Во всех экспериментах одинаковое стратифицированное разбиение 70/30: {int(clf.train_n.iloc[0])} обучающих и {int(clf.test_n.iloc[0])} тестовых профилей. Параметры подбирались GridSearchCV с 4 стратифицированными фолдами на обучающей части, критерий — macro F1. Для дерева проверены max_depth и min_samples_leaf; для леса — n_estimators, max_depth, max_features и min_samples_leaf.

### Сравнительные метрики моделей''')
    add(table(clf,{'method':'Вложение','classifier':'Модель','accuracy':'Accuracy','precision_macro':'Precision macro','recall_macro':'Recall macro','f1_macro':'F1 macro','cv_f1_macro':'CV F1'}))
    add('### Выбранные параметры моделей')
    add(table(clf,{'method':'Вложение','classifier':'Модель','parameters':'Гиперпараметры'}))
    add('### Метрики для каждого класса')
    add(table(pc,{'method':'Вложение','classifier':'Модель','class':'Класс','precision':'Precision','recall':'Recall','f1-score':'F1','support':'Число'}))
    add(fig('compare_classification.png','Сравнение macro F1 на тестовой части'))
    add('### Границы решений и матрицы ошибок\n\nФон обозначает предсказанный класс, точки — истинные классы тестовой части.')
    for method in METHODS:
        add(f'#### {method}')
        add(fig(f'decision_{method}_Decision_Tree.png',f'{method}: Decision Tree, границы и матрица ошибок'))
        add(fig(f'decision_{method}_Random_Forest.png',f'{method}: Random Forest, границы и матрица ошибок'))
    add(f'''Наибольший macro F1 = {bc.f1_macro:.3f} (Accuracy = {bc.accuracy:.3f}) у {bc.classifier} на {bc.method} 2D. При test_n={int(bc.test_n)} один объект меняет accuracy примерно на {100/bc.test_n:.2f} процентного пункта; небольшие различия между моделями нельзя считать статистически доказанными. Результаты следует сравнивать с базовым уровнем случайного угадывания на сбалансированной выборке (accuracy около 1/3), а не с исходной долей самого многочисленного класса.''')
    acc=clf.loc[clf.accuracy.idxmax()]
    add(f'Наибольшая accuracy = {acc.accuracy:.3f} у {acc.classifier} на {acc.method} 2D. Различие между лидерами по accuracy и macro F1 подчёркивает необходимость сравнивать показатели по каждому классу. ARI около нуля и умеренные метрики классификации согласуются с видимым перекрытием классов.')
    add('## 6. Итоговое сравнение')
    add(table(cmp,{'method':'Метод','dimension':'D','trustworthiness':'Trustworthiness','normalized_stress':'Stress','best_ARI_k':'K ARI','best_ARI':'ARI','best_silhouette_k':'K Sil.','best_silhouette':'Silhouette','DT_accuracy':'DT Acc.','DT_macro_F1':'DT F1','RF_accuracy':'RF Acc.','RF_macro_F1':'RF F1'}))
    add(f'''## 7. Выводы и ограничения

1. Лучшее сохранение локальных соседств показали {b2.method} в 2D и {b3.method} в 3D.
2. По ARI лучшее вложение — {ba.method} {int(ba.dimension)}D при K={int(ba.k)}; лучший Silhouette — {bs.method} {int(bs.dimension)}D, K={int(bs.k)}. Это разные критерии кластерной геометрии и соответствия исходным классам.
3. Лучший исследовательский macro F1 получен с использованием {bc.classifier} на {bc.method} 2D. Высокое качество визуализации не гарантирует максимальное качество классификации.

Ограничения эксперимента:

- Признаки смешанного количественного и порядкового типа, требование шести непрерывных признаков не выполнено; условно применено евклидово расстояние.
- Исключение конфликтных и повторяющихся наблюдений изменило распределение, а выборка из {m['analysis_rows']} анкет с равными долями классов не отражает исходную распространённость диабета.
- Масштабирование и вложения построены по всем очищенным объектам до train/test-разбиения. Тестовые объекты участвовали в геометрии карты; стандартный t-SNE не предоставляет transform. Метрики — исследовательское сравнение на уже построенных вложениях, не независимая оценка полного конвейера для новых данных.
- Для строгой проверки обобщения необходим внешний набор либо разбиение до обучения масштабирования и методов с transform.
- Работа учебная, не медицинский диагностический инструмент.''')
    versions='; '.join(f'{name} {ver}' for name,ver in m['versions'].items())
    add(f'''## 8. Программный код и воспроизводимость

- [lab4.py](lab4.py) — код эксперимента с комментариями.
- [make_report.py](make_report.py) — формирование этого Markdown-отчёта.
- [EXPLANATION.md](EXPLANATION.md) — объяснение работы кода.
- [requirements.txt](requirements.txt) — версии библиотек.
- [results/](results/) — графики, параметры и таблицы метрик.

Python {m['python']}; {versions}. random_state={m['random_state']}.

В папке `lab4` выполнить:

```bash
python -m pip install -r requirements.txt
python lab4.py
python make_report.py
```

Назначения отдельных профилей кластерам также создаются локально в `results/cluster_assignments.csv` (этот файл исключён из Git).''')
    target=ROOT/'README.md'; target.write_text('\n\n'.join(sections)+'\n',encoding='utf-8'); print(target)

if __name__=='__main__': main()
