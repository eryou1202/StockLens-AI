"""Three learners, three memory policies. Time indices are benchmark sessions."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from .factors import LABELS

MEMORIES = ("window","decay","dual")
LEARNERS = ("ridge","lightgbm","xgboost")
WEIGHTS = (.35,.40,.25)


def fit(x, y, times, t, mode):
    age = t-10-times
    ok = (age>=0) & np.isfinite(y)
    if mode != "decay":
        ok &= age < (120 if mode=="window" else 60)
    a, b = x.iloc[ok], y[ok]
    if len(a)<100: raise ValueError("not enough mature labels")
    weights = np.exp2(-age[ok]/60) if mode=="decay" else np.ones(len(a))
    weights /= weights.mean()
    models = [Ridge(alpha=2500.,solver="cholesky"),
              LGBMRegressor(n_estimators=65, max_depth=4,num_leaves=12,
                 min_child_samples=120,objective="huber",learning_rate=.05,colsample_bytree=.75,
                 reg_lambda=40.,random_state=42,n_jobs=3,verbosity=-1,deterministic=True,force_col_wise=True),
              XGBRegressor(n_estimators=50,max_depth=3,learning_rate=.05,colsample_bytree=.7,
                 reg_lambda=60.,min_child_weight=120,subsample=.8,n_jobs=3,random_state=42,tree_method="hist")]
    for model in models:
        model.fit(a,b,sample_weight=weights)
    return dict(models=models,train_end=a.index[-1][0],n=len(a))


def predict(bank, x):
    frames = {}
    for mode,item in bank.items():
        frames[mode]=pd.DataFrame({name:m.predict(x) for name,m in zip(LEARNERS,item["models"])},index=x.index)
    frames["dual"] = .5*frames["fast"] + .5*frames["decay"]
    return frames


def scores(frames):
    return pd.DataFrame({mode:frames[mode].dot(np.array(WEIGHTS)) for mode in MEMORIES})


def promote(incumbent, indicators):
    # Challenger must beat the incumbent by 1 IC point on at least 10 settled sessions.
    if len(indicators) < 10: return incumbent
    means = indicators.tail(20).mean()
    leader = means.idxmax()
    return leader if means[leader] > 0 and means[leader] > means[incumbent]+.01 else incumbent


def importance(bank, mode):
    mix = [bank["fast"],bank["decay"]] if mode=="dual" else [bank[mode]]
    ridge = np.mean([m["models"][0].coef_ for m in mix],axis=0)
    gain = np.mean([m["models"][1].booster_.feature_importance(importance_type="gain") for m in mix],axis=0)
    xgb = np.mean([m["models"][2].feature_importances_ for m in mix],axis=0)
    return [dict(feature=k,name=LABELS[k],ridge_coef=float(c),tree_gain=float(g),xgb_importance=float(i))
            for k,c,g,i in zip(mix[0]["models"][0].feature_names_in_,ridge,gain,xgb)]


def explain(bank, mode, x):
    import xgboost as xgb
    mix = [bank["fast"],bank["decay"]] if mode=="dual" else [bank[mode]]
    terms = []
    for m in mix:
        r,l,g = m["models"]
        terms.append(WEIGHTS[0]*x.values*r.coef_ +
                     WEIGHTS[1]*l.predict(x,pred_contrib=True)[:,:-1] +
                     WEIGHTS[2]*g.get_booster().predict(xgb.DMatrix(x,nthread=2),pred_contribs=True)[:,:-1])
    for j,row in enumerate(np.mean(terms,axis=0)):
        def side(sign):
            cols = [i for i in np.argsort(-sign*row) if row[i]*sign>0][:2]
            return [dict(feature=x.columns[i],contribution=float(row[i]),rank_z=float(x.iloc[j,i]),
                         text=LABELS[x.columns[i]]+("提高本次评分" if sign>0 else "拉低本次评分")) for i in cols]
        yield dict(positive=side(1),risks=side(-1))
