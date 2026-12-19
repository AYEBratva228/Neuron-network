"""Lab 4: exploratory manifold learning, clustering and classification.

Run with the project's .venv: python lab4.py
The public BRFSS 2015 three-class CSV is used alongside the script.
Per-profile cluster assignments are generated locally and excluded from Git.
All fitted embeddings are transductive research comparisons.
"""
from __future__ import annotations

import inspect
import json
import platform
import warnings
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import MDS, Isomap, LocallyLinearEmbedding, TSNE, trustworthiness
from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report,
                             confusion_matrix, normalized_mutual_info_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from umap import UMAP

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'diabetes_012_health_indicators_BRFSS2015.csv'
OUT = ROOT / 'results'
SEED = 42
CLASSES = ['No diabetes', 'Prediabetes', 'Diabetes']
COLORS = ['#2878b5', '#e69f00', '#ce4452']
METHODS = ['MDS', 'Isomap', 'LLE', 't-SNE', 'UMAP']
LABEL_COL = 'Diabetes_012'
FEATURES = ['BMI', 'MentHlth', 'PhysHlth', 'GenHlth', 'Age', 'Education', 'Income']
PER_CLASS = 300


def save_fig(fig, path):
    fig.savefig(OUT / path, dpi=145, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def save_table(df, name):
    df.to_csv(OUT / name, index=False, encoding='utf-8-sig')


def prepare_data():
    raw = pd.read_csv(SOURCE)
    raw.columns = raw.columns.str.strip()
    features = FEATURES.copy()
    raw[LABEL_COL] = pd.to_numeric(raw[LABEL_COL], errors='coerce')
    if len(features) < 6:
        raise ValueError('At least six numerical features are required')
    data = raw[features + [LABEL_COL]].copy()
    for column in features:
        data[column] = pd.to_numeric(data[column], errors='coerce')
    data[features] = data[features].replace([np.inf, -np.inf], np.nan)
    nulls = data.isna().sum()
    invalid = data.isna().any(axis=1) | ~data[LABEL_COL].isin([0, 1, 2])
    valid = data.loc[~invalid].copy()
    # Identical feature vectors must not leak across train and test splits.
    # A profile with inconsistent labels would not have a unique target.
    conflicting = valid.groupby(features, dropna=False)[LABEL_COL].transform('nunique') > 1
    unambiguous = valid.loc[~conflicting].copy()
    unique = unambiguous.drop_duplicates(subset=features).reset_index(drop=True)
    if len(unique) < 30:
        raise ValueError('Too few distinct observations')
    # Equal-sized stratified sample: each original class is represented adequately.
    sample = pd.concat([g.sample(n=PER_CLASS, random_state=SEED)
                        for _, g in unique.groupby(LABEL_COL)]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    y = sample[LABEL_COL].astype(int).to_numpy()
    x_raw = sample[features]
    x = StandardScaler().fit_transform(x_raw)
    desc = x_raw.describe().T[['mean', 'std', 'min', 'max']].reset_index(names='feature')
    q1, q3 = x_raw.quantile(.25), x_raw.quantile(.75)
    iqr = q3 - q1
    outliers = ((x_raw < q1 - 1.5 * iqr) | (x_raw > q3 + 1.5 * iqr)).sum()
    desc['IQR_flags'] = desc['feature'].map(outliers)
    desc['missing_raw'] = desc['feature'].map(nulls)
    save_table(desc, 'descriptive_statistics.csv')
    corr = x_raw.corr(method='pearson')
    corr.to_csv(OUT / 'correlation.csv', encoding='utf-8-sig')
    strong = [(a, b, corr.loc[a, b]) for i, a in enumerate(features) for b in features[i+1:]
              if abs(corr.loc[a, b]) >= .8]
    save_table(pd.DataFrame(strong, columns=['feature_1', 'feature_2', 'pearson_r']),
               'strong_correlations.csv')
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, cmap='vlag', center=0, vmin=-1, vmax=1, ax=ax, square=True)
    ax.set_title('Pearson correlations — unique profiles')
    save_fig(fig, 'correlation.png')
    balance = pd.DataFrame({'class': CLASSES,
                            'raw': raw[LABEL_COL].value_counts().reindex([0,1,2], fill_value=0).to_numpy(),
                            'unique': unique[LABEL_COL].value_counts().reindex([0,1,2], fill_value=0).to_numpy(),
                            'sample': sample[LABEL_COL].value_counts().reindex([0,1,2], fill_value=0).to_numpy()})
    save_table(balance, 'class_balance.csv')
    metadata = {'source': SOURCE.name, 'raw_rows': len(raw), 'raw_columns': len(raw.columns),
                'numeric_features': features, 'feature_count': len(features),
                'missing_or_invalid_rows': int(invalid.sum()), 'conflicting_label_rows': int(conflicting.sum()),
                'duplicate_feature_profiles_removed': len(unambiguous)-len(unique),
                'unique_rows': len(unique), 'analysis_rows': len(sample), 'class_counts': balance.to_dict('records'),
                'sample_per_class': PER_CLASS, 'sample_policy': 'equal allocation stratified sample after removing conflicting profiles and duplicates',
                'raw_duplicate_rows': int(raw.duplicated().sum()),
                'iqr_flagged_cells': int(outliers.sum()),
                'outlier_policy': 'IQR flags reported; valid values retained, not clipped',
                'scale': 'StandardScaler on the entire stratified sample (exploratory embeddings)',
                'random_state': SEED, 'python': platform.python_version(),
                'versions': {p: version(p) for p in ['numpy','scipy','pandas','scikit-learn',
                                                      'umap-learn','matplotlib','seaborn']}}
    (OUT / 'data_summary.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Data: {len(raw)} rows -> {len(unique)} unique profiles -> {len(sample)} sampled profiles; {len(features)} features', flush=True)
    return x, y, metadata


def configs(n):
    # At least two fixed configurations for every algorithm in every dimension.
    # Larger neighbour counts reduce isolated components on repeated/ordinal data.
    return {
        'MDS': [{'n_init': 1, 'max_iter': 150}, {'n_init': 2, 'max_iter': 250}],
        'Isomap': [{'n_neighbors': min(15, n-1)}, {'n_neighbors': min(30, n-1)}],
        'LLE': [{'n_neighbors': min(12, n-1), 'reg': .001},
                {'n_neighbors': min(25, n-1), 'reg': .01}],
        't-SNE': [{'perplexity': min(10, n-1), 'max_iter': 1000},
                  {'perplexity': min(30, n-1), 'max_iter': 1000}],
        'UMAP': [{'n_neighbors': min(10, n-1), 'min_dist': .1},
                 {'n_neighbors': min(25, n-1), 'min_dist': .4}],
    }


def make_model(method, dim, params):
    if method == 'MDS':
        # scikit-learn renamed its bool metric parameter in newer releases.
        extra = {'metric_mds': True, 'init': 'random'} if 'metric_mds' in inspect.signature(MDS).parameters else {'metric': True}
        return MDS(n_components=dim, normalized_stress=True, random_state=SEED, n_jobs=1, **extra, **params)
    if method == 'Isomap':
        return Isomap(n_components=dim, n_jobs=1, **params)
    if method == 'LLE':
        return LocallyLinearEmbedding(n_components=dim, random_state=SEED, n_jobs=1, **params)
    if method == 't-SNE':
        return TSNE(n_components=dim, random_state=SEED, init='pca', learning_rate='auto', n_jobs=1, **params)
    return UMAP(n_components=dim, random_state=SEED, metric='euclidean', n_jobs=1, **params)


def scatter(ax, coordinates, labels, names, colors, title):
    dim = coordinates.shape[1]
    for i, (name, color) in enumerate(zip(names, colors)):
        data = coordinates[labels == i]
        if not len(data):
            continue
        if dim == 2:
            ax.scatter(data[:,0], data[:,1], label=name, c=[color], s=14, alpha=.62, edgecolors='white', linewidths=.35)
        else:
            ax.scatter(data[:,0], data[:,1], data[:,2], label=name, c=[color], s=12, alpha=.62, depthshade=False)
    ax.set_xlabel('Component 1'); ax.set_ylabel('Component 2')
    if dim == 3:
        ax.set_zlabel('Component 3'); ax.view_init(elev=24, azim=40)
    ax.set_title(title); ax.legend(loc='best', fontsize=8)


def embeddings(x, y):
    selected, records = {}, []
    params_all = configs(len(x))
    for method in METHODS:
        for dim in [2,3]:
            runs = []
            for idx, params in enumerate(params_all[method], 1):
                model = make_model(method, dim, params)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    z = model.fit_transform(x)
                tw = float(trustworthiness(x, z, n_neighbors=10))
                stress = float(model.stress_) if method == 'MDS' else np.nan
                row = {'method': method, 'dimension': dim, 'configuration': idx,
                       'parameters': json.dumps(params), 'trustworthiness': tw, 'normalized_stress': stress,
                       'warnings': ' | '.join(str(w.message) for w in caught)}
                records.append(row); runs.append((tw, idx, z, row))
            # Selection uses only preservation of local neighborhoods, not class labels.
            tw, idx, z, row = max(runs, key=lambda a: (a[0], -a[1]))
            selected[(method,dim)] = z
            for _, _, _, record in runs:
                record['selected'] = record is row
            fig = plt.figure(figsize=(7.8, 6.1)); ax = fig.add_subplot(111, projection='3d' if dim==3 else None)
            scatter(ax, z, y, CLASSES, COLORS, f'{method} — {dim}D | config {idx}, trustworthiness={tw:.3f}')
            save_fig(fig, f'embedding_{method}_{dim}D.png')
            print(f'{method} {dim}D: config {idx}, trustworthiness {tw:.4f}', flush=True)
    pd.DataFrame(records).to_csv(OUT / 'embedding_configs.csv', index=False, encoding='utf-8-sig')
    return selected, pd.DataFrame(records)


def cluster_all(selected, y):
    metrics, composition, assignments = [], [], []
    cmap = plt.get_cmap('tab10')
    for (method,dim), z in selected.items():
        fig = plt.figure(figsize=(12, 10))
        for i,k in enumerate(range(3,7),1):
            model = KMeans(n_clusters=k, n_init=20, random_state=SEED)
            cluster = model.fit_predict(z)
            sil = float(silhouette_score(z, cluster)) if len(set(cluster)) > 1 else np.nan
            ari = float(adjusted_rand_score(y, cluster)); nmi = float(normalized_mutual_info_score(y, cluster))
            metrics.append({'method':method,'dimension':dim,'k':k,'silhouette':sil,'ARI':ari,'NMI':nmi,'inertia':model.inertia_})
            for c in range(k):
                group_y = y[cluster==c]; total = len(group_y)
                for j,name in enumerate(CLASSES):
                    count = int((group_y==j).sum())
                    composition.append({'method':method,'dimension':dim,'k':k,'cluster':c+1,
                                        'class':name,'count':count,'cluster_size':total,
                                        'percent_within_cluster':100*count/total if total else 0})
            for sample_id, (label, cl) in enumerate(zip(y,cluster),1):
                assignments.append({'method':method,'dimension':dim,'k':k,'profile_index':sample_id,
                                    'original_class':CLASSES[label],'cluster':int(cl)+1})
            ax = fig.add_subplot(2,2,i, projection='3d' if dim==3 else None)
            scatter(ax,z,cluster,[f'C{c+1}' for c in range(k)],[cmap(c) for c in range(k)],
                    f'K={k} | silhouette={sil:.3f}, ARI={ari:.3f}')
        fig.suptitle(f'{method} {dim}D: K-means clustering', fontsize=15)
        fig.tight_layout(); save_fig(fig, f'clusters_{method}_{dim}D.png')
    save_table(pd.DataFrame(metrics),'clustering_metrics.csv')
    save_table(pd.DataFrame(composition),'cluster_composition.csv')
    save_table(pd.DataFrame(assignments),'cluster_assignments.csv')
    return pd.DataFrame(metrics)


def classify_all(selected,y):
    indices = np.arange(len(y))
    train,test = train_test_split(indices,test_size=.30,stratify=y,random_state=SEED)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    metrics, class_scores, confusion = [], [], []
    for method in METHODS:
        z=selected[(method,2)]
        models = {'Decision Tree': (DecisionTreeClassifier(random_state=SEED),
                                     {'max_depth':[3,5,None], 'min_samples_leaf':[1,3,5]}),
                  'Random Forest': (RandomForestClassifier(random_state=SEED,n_jobs=1),
                                    {'n_estimators':[100,200],'max_depth':[4,None],'max_features':['sqrt',None],
                                     'min_samples_leaf':[1,3]})}
        for name,(model,grid) in models.items():
            search=GridSearchCV(model,grid,cv=cv,scoring='f1_macro',n_jobs=1)
            search.fit(z[train],y[train]); pred=search.predict(z[test]); best=search.best_estimator_
            report=classification_report(y[test],pred,labels=[0,1,2],target_names=CLASSES,output_dict=True,zero_division=0)
            macros=report['macro avg']
            metrics.append({'method':method,'classifier':name,'accuracy':accuracy_score(y[test],pred),
                            'precision_macro':macros['precision'],'recall_macro':macros['recall'],
                            'f1_macro':macros['f1-score'],'cv_f1_macro':search.best_score_,
                            'parameters':json.dumps(search.best_params_), 'train_n':len(train),'test_n':len(test)})
            for cls in CLASSES:
                class_scores.append({'method':method,'classifier':name,'class':cls,**report[cls]})
            cm=confusion_matrix(y[test],pred,labels=[0,1,2])
            for i,a in enumerate(CLASSES):
                for j,b in enumerate(CLASSES):
                    confusion.append({'method':method,'classifier':name,'actual':a,'predicted':b,'count':int(cm[i,j])})
            # Region predictions are plotted against ONLY held-out points.
            pad=np.maximum(np.ptp(z,axis=0)*.06,.002)
            gx,gy=np.meshgrid(np.linspace(z[:,0].min()-pad[0],z[:,0].max()+pad[0],240),
                              np.linspace(z[:,1].min()-pad[1],z[:,1].max()+pad[1],240))
            region=best.predict(np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape)
            fig,axes=plt.subplots(1,2,figsize=(11,4.7),gridspec_kw={'width_ratios':[1.6,1]})
            from matplotlib.colors import ListedColormap
            axes[0].contourf(gx,gy,region,levels=[-.5,.5,1.5,2.5],cmap=ListedColormap(COLORS),alpha=.22)
            scatter(axes[0],z[test],y[test],CLASSES,COLORS,'Decision regions and held-out points')
            sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,xticklabels=CLASSES,yticklabels=CLASSES,ax=axes[1])
            axes[1].set(xlabel='Predicted',ylabel='Actual',title='Confusion matrix')
            fig.suptitle(f'{method} — {name} | accuracy={metrics[-1]["accuracy"]:.3f}, macro F1={macros["f1-score"]:.3f}')
            fig.tight_layout(); save_fig(fig,f'decision_{method}_{name.replace(" ","_")}.png')
            print(f'{method} / {name}: macro F1={macros["f1-score"]:.4f}',flush=True)
    save_table(pd.DataFrame(metrics),'classification_metrics.csv')
    save_table(pd.DataFrame(class_scores),'classification_per_class.csv')
    save_table(pd.DataFrame(confusion),'confusion_matrices.csv')
    return pd.DataFrame(metrics)


def compare(configs_df, clustering, classification):
    rows=[]
    for (method,dim), group in clustering.groupby(['method','dimension'],sort=False):
        config=configs_df[(configs_df.method==method)&(configs_df.dimension==dim)&configs_df.selected].iloc[0]
        best=group.loc[group.ARI.idxmax()]; best_sil=group.loc[group.silhouette.idxmax()]
        row={'method':method,'dimension':dim,'parameters':config.parameters,'trustworthiness':config.trustworthiness,
             'normalized_stress':config.normalized_stress,'best_ARI_k':int(best.k),'best_ARI':best.ARI,
             'NMI_at_best_ARI':best.NMI,'best_silhouette_k':int(best_sil.k),'best_silhouette':best_sil.silhouette}
        if dim==2:
            for _,record in classification[classification.method==method].iterrows():
                key='DT' if record.classifier=='Decision Tree' else 'RF'
                row[f'{key}_accuracy']=record.accuracy; row[f'{key}_macro_F1']=record.f1_macro
        rows.append(row)
    comparison=pd.DataFrame(rows); save_table(comparison,'comparison.csv')
    fig,ax=plt.subplots(figsize=(9,5)); sns.barplot(data=comparison,x='method',y='trustworthiness',hue='dimension',ax=ax)
    ax.set_ylim(0,1); ax.set_title('Neighborhood preservation'); save_fig(fig,'compare_trustworthiness.png')
    fig,ax=plt.subplots(figsize=(9,5)); sns.barplot(data=classification,x='method',y='f1_macro',hue='classifier',ax=ax)
    ax.set_ylim(0,1); ax.set_title('Exploratory classification — macro F1'); save_fig(fig,'compare_classification.png')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for dim,ax in zip([2,3],axes):
        data=clustering[clustering.dimension==dim].pivot(index='method',columns='k',values='ARI').reindex(METHODS)
        sns.heatmap(data,annot=True,fmt='.2f',cmap='YlGnBu',vmin=0,vmax=1,ax=ax); ax.set_title(f'{dim}D — ARI')
    save_fig(fig,'compare_ARI.png')
    return comparison


def main():
    OUT.mkdir(exist_ok=True)
    sns.set_theme(style='whitegrid',font_scale=.98)
    with threadpool_limits(limits=2):
        x,y,_=prepare_data()
        selected,conf=embeddings(x,y)
        cluster=cluster_all(selected,y)
        classification=classify_all(selected,y)
        comparison=compare(conf,cluster,classification)
    print(comparison.round(4).to_string(index=False),flush=True)
    print(f'Results saved in {OUT}',flush=True)


if __name__=='__main__':
    main()
