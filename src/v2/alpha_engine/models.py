"""Small fixed model family. Feature selection is fitted anew on each train fold."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

from .features import NAMES


def robust_weight(fold_ics):
    # Only reward a consistent lead. Never search an optimal weight on the holdout.
    diffs = np.array([a - b for a, b in fold_ics])
    if np.all(diffs > .01):
        return .6
    if np.all(diffs < -.01):
        return .4
    return .5


class Ensemble:
    def __init__(self, weight=.5):
        self.weight = weight
        self.ridge = Ridge(alpha=2500., solver="cholesky")
        self.tree = LGBMRegressor(objective="huber", alpha=.8, n_estimators=90,
                                  learning_rate=.04, max_depth=4, num_leaves=12,
                                  min_child_samples=100, reg_lambda=40., colsample_bytree=.75,
                                  random_state=42, n_jobs=3, deterministic=True,
                                  force_col_wise=True, verbosity=-1)

    def fit(self, x, y):
        if x.empty or not x.index.equals(y.index) or y.isna().any():
            raise ValueError("unaligned or immature training rows")
        corr = x.corr().abs()
        self.columns = []
        for col in x:
            if pd.notna(corr.at[col, col]) and not (corr.loc[col, self.columns] > .92).any():
                self.columns.append(col)
        if not self.columns:
            raise ValueError("no nonconstant features")
        self.ridge.fit(x[self.columns], y)
        self.tree.fit(x[self.columns], y)
        return self

    def components(self, x):
        a = x[self.columns]
        return pd.DataFrame({"ridge": self.ridge.predict(a), "tree": self.tree.predict(a)}, index=x.index)

    def predict(self, x):
        s = self.components(x)
        return self.weight * s.ridge + (1 - self.weight) * s.tree

    def explain(self, x):
        a = x[self.columns]
        linear = a.to_numpy() * self.ridge.coef_
        shap = self.tree.predict(a, pred_contrib=True)[:, :-1]
        terms = self.weight * linear + (1 - self.weight) * shap
        output = []
        values = a.to_numpy()
        for n, row in enumerate(terms):
            def reasons(sign):
                top = [i for i in np.argsort(-sign * row) if sign * row[i] > 0][:2]
                result = []
                for i in top:
                    value = float(values[n, i])
                    level = "偏高" if value > .3 else "偏低" if value < -.3 else "处于中性水平"
                    result.append(dict(feature=self.columns[i], contribution=float(row[i]),
                                       rank_z=value, text=NAMES[self.columns[i]] + level +
                                       ("，提高本次评分" if sign > 0 else "，拉低本次评分")))
                return result
            output.append({"positive": reasons(1), "risks": reasons(-1)})
        return output

