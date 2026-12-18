"""Reproduce the Wine Quality XAI experiment; run from PyCharm or command line."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent
if (ROOT / ".deps").exists():
    sys.path.insert(0, str(ROOT / ".deps"))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import platform
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, mean_absolute_error,
    mean_squared_error, r2_score)
from sklearn.inspection import permutation_importance
import joblib

SEED = 42
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
(OUT / "models").mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / (name + ".png"), dpi=95, bbox_inches="tight")
    plt.close(fig)

def prepare():
    red = pd.read_csv(ROOT / "winequality-red.csv", sep=";").assign(wine_type=0)
    white = pd.read_csv(ROOT / "winequality-white.csv", sep=";").assign(wine_type=1)
    raw = pd.concat([red, white], ignore_index=True)
    Xcols = [c for c in raw if c != "quality"]
    # Remove identical rows, then conflicting profiles, so no profile leaks across splits.
    missing = int(raw.isna().sum().sum())
    assert missing == 0 and np.isfinite(raw.to_numpy()).all()
    unique = raw.drop_duplicates()
    conflicts = unique.duplicated(Xcols, keep=False)
    data = unique.loc[~conflicts].copy()
    X = data[Xcols]
    y = (data.quality >= 7).astype(int)
    tr, rem = train_test_split(data.index, test_size=.4, random_state=SEED, stratify=y)
    va, te = train_test_split(rem, test_size=.5, random_state=SEED, stratify=y.loc[rem])
    stats = dict(raw=len(raw), red=len(red), white=len(white), missing=missing,
                 duplicate=int(len(raw)-len(unique)), conflicting=int(conflicts.sum()),
                 final=len(data), class_counts=y.value_counts().sort_index().to_dict(),
                 quality_counts=data.quality.value_counts().sort_index().to_dict(),
                 splits={k:len(v) for k,v in zip(["train","validation","test"],[tr,va,te])},
                 test_class_counts=y.loc[te].value_counts().sort_index().to_dict())
    data.describe().T.to_csv(OUT / "descriptive.csv")
    pd.DataFrame({"row_id":np.concatenate([tr,va,te]),"split":np.repeat(
        ["train","validation","test"],[len(tr),len(va),len(te)])}).to_csv(OUT / "splits.csv",index=False)
    fig, axs = plt.subplots(1,2,figsize=(8,3))
    data.quality.value_counts().sort_index().plot.bar(ax=axs[0],color="#366897",title="Wine quality")
    y.value_counts().sort_index().plot.bar(ax=axs[1],color="#398e80",title="Quality >= 7")
    save_fig(fig,"distribution")
    return data,X,y,tr,va,te,stats

def candidates(task):
    if task=="classification":
        return [
          ("logistic", lambda p:make_pipeline(StandardScaler(), LogisticRegression(**p,random_state=SEED,max_iter=1500)), {"C":[.1,1,10],"class_weight":[None,"balanced"]}),
          ("rf", lambda p:RandomForestClassifier(**p,random_state=SEED,n_jobs=2), {"n_estimators":[100,180],"max_depth":[8,None],"min_samples_leaf":[2],"class_weight":[None,"balanced"]}),
          ("gb", lambda p:GradientBoostingClassifier(**p,random_state=SEED), {"n_estimators":[100,160],"learning_rate":[.05,.1],"max_depth":[2,3]}),
          ("mlp", lambda p:make_pipeline(StandardScaler(),MLPClassifier(**p,random_state=SEED,max_iter=350,early_stopping=True,validation_fraction=.15,n_iter_no_change=20)), {"hidden_layer_sizes":[(32,16),(64,32)],"alpha":[.001,.01],"learning_rate_init":[.001]})]
    return [
      ("rf",lambda p:RandomForestRegressor(**p,random_state=SEED,n_jobs=2), {"n_estimators":[100,180],"max_depth":[10,None],"min_samples_leaf":[2,4]}),
      ("gb",lambda p:GradientBoostingRegressor(**p,random_state=SEED), {"n_estimators":[100,160],"learning_rate":[.05,.1],"max_depth":[2,3]}),
      ("mlp",lambda p:make_pipeline(StandardScaler(),MLPRegressor(**p,random_state=SEED,max_iter=350,early_stopping=True,validation_fraction=.15,n_iter_no_change=20)), {"hidden_layer_sizes":[(32,16),(64,32)],"alpha":[.001,.01],"learning_rate_init":[.001]})]

def predict(model,X,task):
    return model.predict_proba(X)[:,1] if task=="classification" else model.predict(X)

def tune(factory,grid,Xtr,ytr,Xva,yva,task):
    trials=[]
    best=-np.inf
    for params in ParameterGrid(grid):
        model=factory(params)
        model.fit(Xtr,ytr)
        p=predict(model,Xva,task)
        score=f1_score(yva,p>=.5,zero_division=0) if task=="classification" else -mean_absolute_error(yva,p)
        trials.append({"params":params,"score":float(score)})
        if score>best:
            best, winner, config=score,model,params
    return winner,config,best,trials

def shapley(model, background, examples,task, n_paths=48):
    """Interventional permutation SHAP: average marginal contributions along random paths.
    Each background row occurs equally often; additivity holds to numerical precision.
    If SHAP is installed, use its permutation implementation instead.
    """
    try:
        import shap
    except ImportError:
        shap=None
    if shap is not None:
        fun=lambda z: predict(model,pd.DataFrame(z,columns=examples.columns),task)
        ex=shap.Explainer(fun,background,algorithm="permutation",seed=SEED)(examples,max_evals=2*examples.shape[1]*24+1)
        return np.asarray(ex.values),np.asarray(ex.base_values), "shap.PermutationExplainer "+shap.__version__
    rng=np.random.default_rng(SEED)
    B=background.to_numpy()
    E=examples.to_numpy()
    n,d=E.shape
    paths=[]; orders=[]
    for i in range(n_paths):
        order=rng.permutation(d)
        start=np.broadcast_to(B[i%len(B)],(n,d)).copy()
        trajectory=[start.copy()]
        for j in order:
            start[:,j]=E[:,j]
            trajectory.append(start.copy())
        paths.append(np.stack(trajectory,axis=1))
        orders.append(order)
    stack=np.stack(paths)
    pred=predict(model,pd.DataFrame(stack.reshape(-1,d),columns=examples.columns),task).reshape(n_paths,n,d+1)
    phi=np.zeros((n,d))
    for i,order in enumerate(orders):
        phi[:,order]+=np.diff(pred[i],axis=1)/n_paths
    return phi,pred[:,:,0].mean(axis=0),"Monte Carlo permutation Shapley (48 paths)"

def shap_plot(model,background,examples,task,key,local_ids,ytest):
    phi,base,backend=shapley(model,background,examples,task)
    prediction=predict(model,examples,task)
    err=float(np.max(np.abs(base+phi.sum(axis=1)-prediction)))
    assert err<1e-5,err
    ranks=np.argsort(np.abs(phi).mean(axis=0))
    names=np.array(examples.columns)
    fig, ax=plt.subplots(figsize=(7,4.6))
    rng=np.random.default_rng(SEED)
    for pos,j in enumerate(ranks):
        vals=examples.iloc[:,j].to_numpy()
        colors=(vals-vals.min())/(np.ptp(vals)+1e-12)
        sc=ax.scatter(phi[:,j],pos+rng.uniform(-.17,.17,len(vals)),c=colors,cmap="coolwarm",vmin=0,vmax=1,s=10,alpha=.72)
    ax.set_yticks(range(len(names)),names[ranks]);ax.axvline(0,color="gray",lw=.8)
    ax.set_xlabel("SHAP contribution ("+("P(class 1)" if task=="classification" else "quality points")+")")
    fig.colorbar(sc,ax=ax,label="Normalized feature value")
    ax.set_title(key+" — SHAP summary")
    save_fig(fig,key+"_summary")
    info=[]
    for number,idx in enumerate(local_ids):
        k=examples.index.get_loc(idx)
        order=np.argsort(np.abs(phi[k]))[::-1]
        fig,axs=plt.subplots(2,1,figsize=(8,7.2),gridspec_kw={"height_ratios":[1,3]})
        ax=axs[0]
        # Force plot: signed contributions arranged around the base value.
        # Separate positive and negative forces on two rows to avoid overplotting.
        cur=float(base[k])
        for j in order[phi[k,order]>0]:
            v=phi[k,j]; end=cur+v
            ax.annotate("",xy=(end,.16),xytext=(cur,.16),arrowprops={"arrowstyle":"-|>","color":"#b83951","lw":3})
            cur=end
        for j in order[phi[k,order]<0]:
            v=phi[k,j];end=cur+v
            ax.annotate("",xy=(end,-.16),xytext=(cur,-.16),arrowprops={"arrowstyle":"-|>","color":"#286cab","lw":3})
            cur=end
        ax.axvline(base[k],color="gray",ls="--",label=f"base {base[k]:.3f}")
        ax.axvline(prediction[k],color="black",label=f"prediction {prediction[k]:.3f}")
        hi=float(base[k]+np.maximum(phi[k],0).sum())
        lo=min(float(base[k]),float(prediction[k]))
        margin=max((hi-lo)*.15,.015)
        ax.set_xlim(lo-margin,hi+margin)
        ax.set_ylim(-.35,.35);ax.set_yticks([]);ax.legend(loc="upper left",fontsize=8)
        ax.set_title("Force plot — red increases, blue decreases")
        ax=axs[1]; current=float(base[k])
        for pos,j in enumerate(order):
            v=float(phi[k,j]);end=current+v
            ax.barh(pos,abs(v),left=min(current,end),color="#b83951" if v>0 else "#286cab")
            current=end
        ax.set_yticks(range(len(names)),[f"{names[j]} = {examples.iloc[k,j]:.3g}  ({phi[k,j]:+.3f})" for j in order])
        ax.margins(x=.08)
        ax.invert_yaxis(); ax.axvline(base[k],ls="--",color="gray");ax.axvline(prediction[k],color="black")
        ax.set_title(f"Waterfall — row {idx}, actual {ytest.loc[idx]}, prediction {prediction[k]:.3f}")
        save_fig(fig,f"{key}_local{number+1}")
        info.append(dict(index=int(idx),actual=float(ytest.loc[idx]),prediction=float(prediction[k]),base=float(base[k]),
                         strongest=[{"feature":str(names[j]),"value":float(examples.iloc[k,j]),"shap":float(phi[k,j])} for j in order[:3]]))
    pd.DataFrame(phi,index=examples.index,columns=names).to_csv(OUT/(key+"_shap.csv"))
    return dict(backend=backend,max_additivity_error=err,top=list(names[ranks[::-1]][:5]),local=info)

def analyze():
    data,X,y,tr,va,te,stats=prepare()
    all_results=[]
    for task in ["classification","regression"]:
        target=y if task=="classification" else data.quality
        Xtr,Xva,Xte=X.loc[tr],X.loc[va],X.loc[te]
        ytr,yva,yte=target.loc[tr],target.loc[va],target.loc[te]
        for name,factory,grid in candidates(task):
            key=task[:3]+"_"+name
            print("Training",key,flush=True)
            model,params,val,trials=tune(factory,grid,Xtr,ytr,Xva,yva,task)
            joblib.dump(model,OUT/"models"/(key+".joblib"),compress=3)
            p=predict(model,Xte,task)
            if task=="classification":
                pred=p>=.5
                metric=dict(accuracy=accuracy_score(yte,pred),precision=precision_score(yte,pred,zero_division=0),
                    recall=recall_score(yte,pred,zero_division=0),f1=f1_score(yte,pred,zero_division=0),
                    roc_auc=roc_auc_score(yte,p),pr_auc=average_precision_score(yte,p))
                cm=confusion_matrix(yte,pred).tolist()
                errors=np.abs(yte.to_numpy()-p)
            else:
                metric=dict(mae=mean_absolute_error(yte,p),rmse=np.sqrt(mean_squared_error(yte,p)),r2=r2_score(yte,p))
                cm=None;errors=np.abs(yte.to_numpy()-p)
            imp=permutation_importance(model,Xte,yte,scoring="f1" if task=="classification" else "neg_mean_absolute_error",n_repeats=10,random_state=SEED,n_jobs=1)
            rank=np.argsort(imp.importances_mean)
            names=np.array(X.columns)
            fig,axs=plt.subplots(1,2,figsize=(10,4.3))
            axs[0].barh(names[rank],imp.importances_mean[rank],xerr=imp.importances_std[rank],color="#366897")
            axs[0].set_title("Permutation importance (10 repeats)")
            axs[0].set_xlabel("F1 decrease" if task=="classification" else "MAE increase")
            intrinsic=None;intercept=None
            if hasattr(model,"feature_importances_"):
                vals=model.feature_importances_; rr=np.argsort(vals)[-10:]
                axs[1].barh(names[rr],vals[rr],color="#398e80");axs[1].set_title("Impurity-based importance")
                intrinsic=list(names[np.argsort(vals)[::-1]][:5])
            elif name=="logistic":
                est=model[-1];vals=est.coef_[0];rr=np.argsort(np.abs(vals))
                axs[1].barh(names[rr],vals[rr],color=np.where(vals[rr]>0,"#b83951","#286cab"))
                axs[1].set_title("Standardized log-odds coefficients")
                intercept=float(est.intercept_[0])
                pd.DataFrame({"feature":names,"coefficient":vals,"abs_coefficient":abs(vals)}).sort_values("abs_coefficient",ascending=False).to_csv(OUT/"logistic_coefficients.csv",index=False)
            else:
                axs[1].axis("off")
            if cm is not None:
                fig.suptitle(key+f" | confusion matrix {cm}")
            save_fig(fig,key+"_importance")
            # Brute-force PDP on a fixed set of real rows, varying one feature at a time.
            ref=Xte.sample(n=min(250,len(Xte)),random_state=SEED)
            fig,axs=plt.subplots(1,3,figsize=(10,3.2))
            trends=[]
            for ax,j in zip(axs,rank[::-1][:3]):
                col=names[j]
                gridvals=np.unique(np.quantile(ref[col],np.linspace(.05,.95,13)))
                means=[]
                for v in gridvals:
                    changed=ref.copy();changed[col]=v
                    means.append(float(predict(model,changed,task).mean()))
                ax.plot(gridvals,means,marker=".",color="#366897")
                ax.set_xlabel(col);ax.set_ylabel("P(class 1)" if task=="classification" else "quality points")
                trends.append(dict(feature=str(col),first=float(means[0]),last=float(means[-1]),minimum=min(means),maximum=max(means)))
            save_fig(fig,key+"_pdp")
            # Same background and random test rows for each model, plus a typical and atypical object.
            typical=int(yte.index[np.argmin(np.abs(errors-np.median(errors)))])
            unusual=int(yte.index[np.argmax(errors)])
            base=Xtr.sample(n=16,random_state=SEED)
            sample=Xte.sample(n=80,random_state=SEED)
            idx=list(dict.fromkeys(list(sample.index)+[typical,unusual]))
            local=[typical,unusual] if name=="mlp" else [typical]
            sh=shap_plot(model,base,Xte.loc[idx],task,key,local,yte)
            pd.DataFrame({"feature":names,"mean":imp.importances_mean,"std":imp.importances_std}).to_csv(OUT/(key+"_permutation.csv"),index=False)
            all_results.append(dict(key=key,task=task,model=name,parameters=params,validation=float(val),trials=trials,
                metrics={k:float(v) for k,v in metric.items()},confusion=cm,permutation=list(names[rank[::-1]][:5]),
                intrinsic=intrinsic,intercept=intercept,pdp=trends,shap=sh))
            print(key,metric,flush=True)
    meta=dict(stats=stats,models=all_results,environment=dict(python=platform.python_version(),sklearn=sklearn.__version__,
           numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,platform=platform.platform()))
    (OUT/"metrics.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
    return meta

if __name__=="__main__":
    analyze()
