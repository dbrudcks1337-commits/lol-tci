"""
라인별 TCI 지도학습 모델 학습·비교
---------------------------------
TCI_LANE(x, t; θ) = f_θ( z(x_t), t )  ≈  y_t = z( z(gold_t) + z(xp_t) )

- 입력 x : 라인별 누적 피처의 분 단위 z-score (+ 분 t)
- 출력 y : 분 단위 정규화된 골드+경험치 (타겟 구성요소 xp 는 피처에서 제외)
- 검증  : GroupKFold(5, 그룹 = matchId) → 같은 게임의 분 단위 행이 학습/검증에 동시에
          들어가 성능이 부풀려지는 누수를 차단
- 손실  : MSE (보고 지표: RMSE, MAE, R²)
- 보조  : ΔTCI(블루-레드) 부호와 Δy 부호 일치율(동점 구간 하위 10% 제외), ΔTCI 의 승패 AUC

사용:
  python train_models.py sample30        # 30게임 4개 라인
  python train_models.py mid21k          # 미드 21,575게임
  python train_models.py transfer        # mid21k 학습 → sample30 MIDDLE 외부검증
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from common import (FEATURES, LANES, RESULTS, add_target, load_mid21k, load_sample,
                    pair_blue_red, zscore_by_minute)

warnings.filterwarnings("ignore")
SEED = 42


def make_models(large):
    """표본 크기에 맞춰 하이퍼파라미터를 조정한 모델 사전"""
    leaf = 200 if large else 10
    return {
        "Linear": LinearRegression(),
        "Ridge": RidgeCV(alphas=np.logspace(-3, 3, 13)),
        "Lasso": LassoCV(alphas=30, cv=3, random_state=SEED, max_iter=5000),
        "DecisionTree": DecisionTreeRegressor(max_depth=10 if large else 5,
                                              min_samples_leaf=leaf, random_state=SEED),
        "RandomForest": RandomForestRegressor(
            n_estimators=150 if large else 300, min_samples_leaf=leaf,
            max_features=0.5, max_samples=0.15 if large else None,
            n_jobs=-1, random_state=SEED),
        "XGBoost": XGBRegressor(
            n_estimators=600 if large else 300, learning_rate=0.05,
            max_depth=6 if large else 3, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=leaf, reg_lambda=1.0, tree_method="hist",
            n_jobs=2, random_state=SEED),
        "LightGBM": LGBMRegressor(
            n_estimators=600 if large else 300, learning_rate=0.05,
            num_leaves=63 if large else 15, min_child_samples=leaf,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, n_jobs=2, random_state=SEED, verbose=-1),
        "MLP": MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                            learning_rate_init=1e-3, batch_size=512 if large else 64,
                            max_iter=60 if large else 400, early_stopping=True,
                            n_iter_no_change=8, random_state=SEED),
    }


# 학습 시간 절약을 위해 대용량 데이터에서 일부 모델은 학습 행을 표본추출
SUBSAMPLE_LARGE = {"MLP": 250_000, "RandomForest": None, "DecisionTree": None}


def prepare(df, lane):
    df = add_target(df)
    feats = FEATURES[lane]
    X = zscore_by_minute(df, feats)
    X["minute"] = (df["minute"] - 20) / 10.0      # 시간 t (스케일 조정)
    return df, X, feats + ["minute"]


def pair_metrics(df, pred_col):
    """ΔTCI vs Δy 부호 일치율(하위 10% |Δy| 제외), Pearson, ΔTCI→승패 AUC(5~20분)"""
    d = pair_blue_red(df, ["y", pred_col, "y_gold"])
    eps = d["y"].abs().quantile(0.10)
    used = d[d["y"].abs() >= eps]
    sign_acc = float((np.sign(used["y"]) == np.sign(used[pred_col])).mean())
    pear = float(np.corrcoef(d["y"], d[pred_col])[0, 1])
    early = d[d.minute.between(5, 20)]
    auc_win = float(np.mean([roc_auc_score(g.blueWin, g[pred_col])
                             for _, g in early.groupby("minute") if g.blueWin.nunique() == 2]))
    auc_win_y = float(np.mean([roc_auc_score(g.blueWin, g["y"])
                               for _, g in early.groupby("minute") if g.blueWin.nunique() == 2]))
    return sign_acc, pear, auc_win, auc_win_y


def run_cv(df, lane, data_name, large):
    df, X, cols = prepare(df, lane)
    y = df["y"].to_numpy()
    groups = df["matchId"].to_numpy()
    gkf = GroupKFold(n_splits=5)
    rng = np.random.default_rng(SEED)
    rows, imp_rows = [], []
    for name, model in make_models(large).items():
        t0 = time.time()
        oof = np.zeros(len(y))
        fold_rmse = []
        for tr, te in gkf.split(X, y, groups):
            if large and SUBSAMPLE_LARGE.get(name) and len(tr) > SUBSAMPLE_LARGE[name]:
                tr = rng.choice(tr, SUBSAMPLE_LARGE[name], replace=False)
            model.fit(X.iloc[tr][cols], y[tr])
            oof[te] = model.predict(X.iloc[te][cols])
            fold_rmse.append(np.sqrt(mean_squared_error(y[te], oof[te])))
        df[f"pred_{name}"] = oof.astype("float32")
        sign_acc, pear, auc_win, auc_win_y = pair_metrics(df, f"pred_{name}")
        rows.append({
            "data": data_name, "lane": lane, "model": name, "n_rows": len(y),
            "n_games": df.matchId.nunique(),
            "RMSE": np.sqrt(mean_squared_error(y, oof)), "MSE": mean_squared_error(y, oof),
            "MAE": mean_absolute_error(y, oof), "R2": r2_score(y, oof),
            "RMSE_fold_sd": float(np.std(fold_rmse)),
            "sign_acc_dTCI_dy": sign_acc, "pearson_dTCI_dy": pear,
            "AUC_win_dTCI_5_20": auc_win, "AUC_win_dy_5_20": auc_win_y,
            "sec": round(time.time() - t0, 1),
        })
        print(f"  {lane:7s} {name:12s} RMSE={rows[-1]['RMSE']:.4f} R2={rows[-1]['R2']:.4f} "
              f"sign={sign_acc:.4f} AUCwin={auc_win:.4f} ({rows[-1]['sec']}s)", flush=True)

        # 해석용: 전체 데이터로 재학습한 계수/중요도
        if name in ("Ridge", "LightGBM"):
            model.fit(X[cols], y)
            vals = model.coef_ if name == "Ridge" else model.booster_.feature_importance("gain")
            if name == "LightGBM":
                vals = vals / vals.sum()
            for f, v in zip(cols, vals):
                imp_rows.append({"data": data_name, "lane": lane, "model": name,
                                 "feature": f, "value": float(v)})

    keep = ["matchId", "side", "minute", "puuid", "champion", "challenger", "win",
            "y", "y_gold"] + [c for c in df.columns if c.startswith("pred_")]
    df[keep].to_csv(RESULTS / f"oof_{data_name}_{lane.lower()}.csv.gz", index=False)
    return pd.DataFrame(rows), pd.DataFrame(imp_rows)


def transfer():
    """미드 21k로 학습한 모델을 30게임 MIDDLE(다른 시즌/패치)에 적용"""
    big, Xb, cols = prepare(load_mid21k(), "MIDDLE")
    small, Xs, _ = prepare(load_sample("MIDDLE"), "MIDDLE")
    rows = []
    for name in ["Ridge", "LightGBM"]:
        m = make_models(True)[name]
        m.fit(Xb[cols], big["y"])
        small[f"pred_{name}"] = m.predict(Xs[cols])
        sign_acc, pear, auc_win, _ = pair_metrics(small, f"pred_{name}")
        rows.append({"model": name, "train": "mid21k (2026, patch 16.x)",
                     "test": "sample30 MIDDLE",
                     "RMSE": np.sqrt(mean_squared_error(small["y"], small[f"pred_{name}"])),
                     "R2": r2_score(small["y"], small[f"pred_{name}"]),
                     "sign_acc_dTCI_dy": sign_acc, "AUC_win_dTCI_5_20": auc_win})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "transfer_mid21k_to_sample30.csv", index=False)
    print(res.round(4).to_string(index=False))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "sample30"
    if mode == "transfer":
        return transfer()
    res, imp = [], []
    if mode == "sample30":
        for lane in LANES:
            r, i = run_cv(load_sample(lane), lane, "sample30", large=False)
            res.append(r); imp.append(i)
    elif mode == "mid21k":
        r, i = run_cv(load_mid21k(), "MIDDLE", "mid21k", large=True)
        res.append(r); imp.append(i)
    pd.concat(res).to_csv(RESULTS / f"model_comparison_{mode}.csv", index=False)
    pd.concat(imp).to_csv(RESULTS / f"feature_importance_{mode}.csv", index=False)


if __name__ == "__main__":
    main()
