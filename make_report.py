"""Build a self-contained, printable HTML report from the actual lab outputs."""
import base64
import html
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
METHODS = ['MDS','Isomap','LLE','t-SNE','UMAP']
CLASS_NAMES = ['Low','Medium','High']

def read(name):
    return pd.read_csv(RESULTS / name)

def esc(s):
    return html.escape(str(s))

def table(frame, columns=None, digits=3):
    frame = frame.copy()
    if columns:
        frame = frame[list(columns)].rename(columns=columns)
    for c in frame.columns:
        if pd.api.types.is_float_dtype(frame[c]):
            frame[c] = frame[c].map(lambda x: '—' if pd.isna(x) else f'{x:.{digits}f}')
    return frame.to_html(index=False, border=0, escape=True, na_rep='—', classes='data')

def figure(name, caption):
    encoded = base64.b64encode((RESULTS/name).read_bytes()).decode('ascii')
    return f'<figure><img src="data:image/png;base64,{encoded}" alt="{esc(caption)}"><figcaption>{esc(caption)}</figcaption></figure>'

def section(title, content):
    return f'<section><h2>{esc(title)}</h2>{content}</section>'

def main():
    m = json.loads((RESULTS/'data_summary.json').read_text(encoding='utf-8'))
    desc = read('descriptive_statistics.csv')
    conf = read('embedding_configs.csv')
    clusters = read('clustering_metrics.csv')
    comp = read('cluster_composition.csv')
    clas = read('classification_metrics.csv')
    perclass = read('classification_per_class.csv')
    comparison = read('comparison.csv')
    selected = conf[conf.selected.astype(str).str.lower().eq('true')]
    best2 = selected[selected.dimension==2].sort_values('trustworthiness',ascending=False).iloc[0]
    best3 = selected[selected.dimension==3].sort_values('trustworthiness',ascending=False).iloc[0]
    best_ari = clusters.loc[clusters.ARI.idxmax()]
    best_sil = clusters.loc[clusters.silhouette.idxmax()]
    best_clas = clas.loc[clas.f1_macro.idxmax()]
    strong = read('strong_correlations.csv')
    pages = []
    pages.append('''<header><p class="eyebrow">Лабораторная работа № 4</p><h1>Снижение размерности признакового пространства методами обучения многообразию</h1><p>Набор данных: Cancer Patient Dataset</p><p>Студент: ____________________ &nbsp; Группа: __________ &nbsp; Вариант: __________</p></header>''')
    pages.append(section('1. Цель и задачи', '<p>Получить практические навыки снижения размерности, визуализации многомерных данных, кластеризации и классификации на низкоразмерных вложениях. Применить пять методов в 2D и 3D, сравнить конфигурации, выполнить K-means при K=3, 4, 5, 6 и обучить дерево решений и случайный лес.</p>'))
    versions = ', '.join(f'{name} {ver}' for name,ver in m['versions'].items())
    pages.append(section('2. Исходные данные и предварительная обработка',
        f'<p>Источник: предоставленный файл <code>{esc(m["source"])}</code>; первичный источник и номер варианта не указаны. Исходная таблица содержит {m["raw_rows"]} записей и {m["raw_columns"]} столбцов. Целевая переменная Level содержит три исходных класса. Из признакового пространства исключены идентификатор Patient Id, категориальный код Gender и целевая переменная Level.</p>'
        f'<p>Использовано {m["feature_count"]} числовых признака: возраст и порядковые балльные оценки факторов риска и симптомов. Большинство признаков не являются непрерывными в строгом смысле. Это отступление от требования методички о шести непрерывных признаках; числовые ранги применяются как приближение для данного учебного эксперимента.</p>'
        f'<p>Обнаружено {m["missing_or_invalid_rows"]} строк с пропусками, бесконечными или некорректными значениями, {m["raw_duplicate_id_count"]} повторов ID, {m["raw_duplicate_rows_including_id"]} точных повторов исходных строк. По выбранным признакам обнаружены повторяющиеся профили: удалено {m["duplicate_feature_profiles_removed"]} повторов, противоречивых меток для одинаковых профилей — {m["conflicting_label_rows"]}. Осталось {m["analysis_rows"]} уникальных профилей. Это исключает совпадение одинаковых векторов в train и test, но меняет исходное распределение.</p>'
        + table(read('class_balance.csv'),{'class':'Класс','raw':'Исходных записей','unique':'Уникальных профилей'})
        + f'<p>Выбросы проверены по правилу 1,5 IQR, отмечено {m["iqr_flagged_cells"]} значений. Валидные значения оставлены без усечения. Признаки стандартизированы StandardScaler: z=(x−μ)/σ. Использован фиксированный random_state={m["random_state"]}.</p>'
        + '<h3>Описательная статистика уникальных профилей</h3>' + table(desc,{'feature':'Признак','mean':'Среднее','std':'Ст. откл.','min':'Мин.','max':'Макс.','IQR_flags':'IQR','missing_raw':'Пропуски'},2)
        + '<h3>Корреляции (|r| ≥ 0,8)</h3>' + table(strong,{'feature_1':'Признак 1','feature_2':'Признак 2','pearson_r':'r'})
        + figure('correlation.png','Матрица корреляций Пирсона до стандартизации')
        + f'<p class="note">Среда: Python {m["python"]}; {esc(versions)}.</p>'))
    methods = {'MDS':'Сохраняет попарные расстояния. Для него дополнительно рассчитан нормированный stress; меньше — лучше.',
               'Isomap':'Аппроксимирует геодезические расстояния через граф ближайших соседей.',
               'LLE':'Сохраняет локальные линейные отношения между соседними объектами.',
               't-SNE':'Сохраняет вероятностные локальные сходства; расстояния между удалёнными группами не являются точными.',
               'UMAP':'Строит граф локальных соседств и оптимизирует низкоразмерное представление.'}
    cfg = conf.copy(); cfg['selected'] = cfg.selected.map(lambda x:'да' if str(x).lower()=='true' else 'нет')
    pages.append(section('3. Построение и подбор параметров вложений',
        '<p>Для каждого метода и каждой размерности выполнены две конфигурации (20 запусков). Итоговое вложение выбиралось по максимальному trustworthiness при 10 соседях; метки классов в выборе параметров не использовались. При равенстве оставлялась первая конфигурация. Значение trustworthiness близкое к 1 означает лучшее сохранение локальных соседств. Координаты не имеют физического смысла.</p>'
        + table(cfg,{'method':'Метод','dimension':'Размерность','configuration':'Конф.','parameters':'Параметры','trustworthiness':'Trustworthiness','normalized_stress':'Stress','selected':'Выбрана'})
        + '<p>В MDS увеличение числа инициализаций в 2D не улучшило результат; в 3D вторая конфигурация дала чуть меньший stress, но первая лучше сохранила соседства. Для Isomap и LLE увеличение числа соседей улучшило trustworthiness; для t-SNE лучшим оказался perplexity=30, для UMAP — n_neighbors=25, min_dist=0.4. Для UMAP использована установленная версия библиотеки и её текущий режим оптимизации.</p>'
        + ''.join(f'<h3>{name}</h3><p>{methods[name]}</p><div class="pair">{figure(f"embedding_{name}_2D.png",f"{name} — 2D, цвет исходного класса")}{figure(f"embedding_{name}_3D.png",f"{name} — 3D, цвет исходного класса")}</div>' for name in METHODS)
        + figure('compare_trustworthiness.png','Сопоставление сохранения локальных соседств')
        + f'<p>Лучшее сохранение соседств в 2D у {best2.method} ({best2.trustworthiness:.3f}), в 3D у {best3.method} ({best3.trustworthiness:.3f}). В 2D t-SNE визуально разделяет Low и High, однако Medium образует несколько групп и частично пересекается с другими классами. UMAP 3D даёт выраженные компактные группы. В LLE заметны сжатые участки, в Isomap и MDS — несколько перекрывающихся подгрупп. 3D t-SNE хуже сохранил соседства, чем его 2D-вариант. Видимое разделение само по себе не доказывает превосходство по классификации.</p>'))
    pages.append(section('4. Кластеризация K-means',
        '<p>K-means применён независимо к каждому из 10 итоговых вложений при K=3, 4, 5, 6 (40 экспериментов), n_init=20, random_state=42. Истинные метки не использовались при обучении. Silhouette измеряет геометрическую компактность и разделение кластеров; ARI и NMI — согласованность кластеров с исходными классами.</p>'
        + table(clusters,{'method':'Метод','dimension':'D','k':'K','silhouette':'Silhouette','ARI':'ARI','NMI':'NMI','inertia':'Inertia'})
        + figure('compare_ARI.png','ARI для каждого метода, размерности и K')
        + f'<p>Наибольший ARI = {best_ari.ARI:.3f} и NMI = {best_ari.NMI:.3f} при {best_ari.method} {int(best_ari.dimension)}D и K={int(best_ari.k)}. Максимальный Silhouette = {best_sil.silhouette:.3f} получен на {best_sil.method} {int(best_sil.dimension)}D при K={int(best_sil.k)}, однако соответствующий ARI составляет {best_sil.ARI:.3f}. Это показывает, что геометрические группы не обязательно совпадают с классами.</p>'
        + '<p>В таблицах состава кластеров приведено количество и доля каждого класса внутри кластера. Процент = число объектов класса в кластере / размер кластера × 100%.</p>'
        + ''.join(cluster_section(name,dim,comp) for name in METHODS for dim in [2,3])))
    pages.append(section('5. Классификация в двумерном пространстве',
        '<p>Для каждого 2D-вложения обучены Decision Tree и Random Forest. Во всех экспериментах одинаковое стратифицированное разбиение 70/30: 83 обучающих и 36 тестовых профилей. Подбор гиперпараметров выполнялся методом GridSearchCV с 4 стратифицированными фолдами на обучающей части, критерий — macro F1. Для дерева проверены max_depth и min_samples_leaf; для леса — n_estimators, max_depth, max_features и min_samples_leaf.</p>'
        + table(clas,{'method':'Вложение','classifier':'Модель','accuracy':'Accuracy','precision_macro':'Precision macro','recall_macro':'Recall macro','f1_macro':'F1 macro','cv_f1_macro':'CV F1'})
        + '<h3>Выбранные параметры моделей</h3>' + table(clas,{'method':'Вложение','classifier':'Модель','parameters':'Параметры'})
        + '<h3>Метрики по каждому классу</h3>' + table(perclass,{'method':'Вложение','classifier':'Модель','class':'Класс','precision':'Precision','recall':'Recall','f1-score':'F1','support':'Число'})
        + figure('compare_classification.png','Сравнение macro F1 на тестовой части')
        + ''.join(f'<h3>{name}</h3>{figure(f"decision_{name}_Decision_Tree.png",f"{name}: границы решений дерева и матрица ошибок")}{figure(f"decision_{name}_Random_Forest.png",f"{name}: границы решений случайного леса и матрица ошибок")}' for name in METHODS)
        + f'<p>Наибольший macro F1 = {best_clas.f1_macro:.3f} (Accuracy = {best_clas.accuracy:.3f}) у {best_clas.classifier} на {best_clas.method} 2D. При test_n=36 один объект меняет accuracy примерно на 2,8 процентного пункта; небольшие различия между моделями нельзя считать статистически доказанными. На MDS и LLE случайный лес превосходит дерево по macro F1, на Isomap и t-SNE дерево немного лучше, а на UMAP результаты равны.</p>'))
    pages.append(section('6. Сравнение и выводы',
        table(comparison,{'method':'Метод','dimension':'D','trustworthiness':'Trustworthiness','normalized_stress':'Stress','best_ARI_k':'K ARI','best_ARI':'ARI','best_silhouette_k':'K Sil.','best_silhouette':'Sil.','DT_accuracy':'DT Acc.','DT_macro_F1':'DT F1','RF_accuracy':'RF Acc.','RF_macro_F1':'RF F1'})
        + f'<p>Для визуального анализа и сохранения локальных соседств предпочтительны {best2.method} в 2D и {best3.method} в 3D. Для кластеризации, согласованной с исходными классами, лучшим оказался {best_ari.method} {int(best_ari.dimension)}D при K={int(best_ari.k)}. Для исследовательской классификации на 2D-карте наибольший macro F1 у {best_clas.classifier} с {best_clas.method}. Различие этих результатов подтверждает, что визуализация, кластеризация и классификация оценивают разные свойства данных.</p>'
        + '<h3>Ограничения</h3><p>1. Использовались преимущественно порядковые балльные признаки, а не шесть непрерывных измерений. Евклидово расстояние между такими оценками — условная модель. 2. Исключение повторов оставило 119 уникальных профилей и изменило веса исходных наблюдений. 3. StandardScaler и вложения построены по всем 119 профилям до train/test-разбиения; тестовые объекты участвовали в геометрии карты. t-SNE не предоставляет стандартный transform для новых объектов; результаты всех моделей — исследовательское сравнение на полученных картах, не независимая проверка полного конвейера на новых пациентах. 4. Для строгой проверки обобщения необходим внешний датасет либо разбиение до обучения масштабирования и методов с transform. Эта работа не является медицинским классификатором для практического применения.</p>'
        + '<h3>Воспроизводимость</h3><p>Программный код с комментариями: lab4.py и make_report.py. Версии пакетов зафиксированы в data_summary.json; параметры и метрики — в CSV-файлах папки results. Все назначения кластеров профилям сохранены в cluster_assignments.csv. Исходные данные, таблицы назначений и визуализации остаются локальными.</p>'))
    css = '''body{font-family:Arial,sans-serif;max-width:1120px;margin:36px auto;padding:0 24px;color:#192735;background:#fff;line-height:1.55}header{border-bottom:2px solid #244c70;padding-bottom:24px}h1{font-size:30px;line-height:1.2;margin:.4em 0}h2{font-size:24px;margin-top:1.5em;color:#173857}h3{font-size:18px;margin-top:1.4em}.eyebrow{font-weight:bold;font-size:16px;color:#244c70}.data{border-collapse:collapse;font-size:12px;width:100%;margin:1em 0;table-layout:auto}.data th,.data td{border:1px solid #ced7e1;padding:6px;vertical-align:top;overflow-wrap:anywhere}.data th{background:#e8eef5;text-align:left}.data tbody tr:nth-child(even){background:#f8fafc}figure{margin:18px 0;break-inside:avoid}figure img{display:block;width:100%;max-width:100%;height:auto}figcaption{text-align:center;color:#435468;font-size:13px;margin:8px 0 16px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.note{font-size:13px;color:#435468}code{font-size:.92em}@media(max-width:700px){.pair{grid-template-columns:1fr}body{padding:0 10px}.data{font-size:10px}}@media print{body{max-width:none;margin:0;padding:0;font-size:10pt}h2,h3{break-after:avoid}thead{display:table-header-group}tr{break-inside:avoid}.data{font-size:9pt}figure{break-inside:avoid}a{color:inherit}}'''
    doc = '<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Лабораторная работа № 4 — Cancer Patient</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>'
    target=RESULTS/'lab4_report.html'; target.write_text(doc,encoding='utf-8'); print(target)

def cluster_section(method,dim,comp):
    sub=comp[(comp.method==method)&(comp.dimension==dim)]
    rows=[]
    for (k,c),g in sub.groupby(['k','cluster']):
        row={'K':int(k),'Кластер':int(c),'Размер':int(g.cluster_size.iloc[0])}
        for cls in CLASS_NAMES:
            r=g[g['class']==cls].iloc[0]; row[cls]=f'{int(r["count"])} ({r.percent_within_cluster:.1f}%)'
        rows.append(row)
    return f'<h3>{method} {dim}D</h3>'+figure(f'clusters_{method}_{dim}D.png',f'{method} {dim}D: четыре варианта K-means')+table(pd.DataFrame(rows))

if __name__=='__main__':
    main()
