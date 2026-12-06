"""
발표/보고서용 '모델 작동 예제' 생성
- Ridge: 실제 계수로 한 선수의 15분 TCI 를 손으로 계산하는 예
- LightGBM: (1) 설명용 축소 모델(깊이 2 트리 3개)의 분기 규칙과 잔차 보정 과정
            (2) 실제 최종 모델에서 트리 수에 따라 예측이 정답에 가까워지는 과정
"""
import json

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge, RidgeCV

from common import FEATURES, RESULTS, add_target, load_mid21k, zscore_by_minute

df = add_target(load_mid21k())
feats = FEATURES["MIDDLE"]
X = zscore_by_minute(df, feats)
X["minute"] = (df["minute"] - 20) / 10.0
cols = feats + ["minute"]
y = df["y"].to_numpy()

# 예시 선수: 15분, 타겟이 상위권(약 +1)인 행 중 하나
cand = df.index[(df.minute == 15) & (df.y.between(0.9, 1.1))]
i = int(cand[0])
row = X.loc[i, cols]
out = {"example": {"matchId": df.loc[i, "matchId"], "side": df.loc[i, "side"],
                   "minute": 15, "champion": df.loc[i, "champion"],
                   "raw": {f: float(df.loc[i, f]) for f in feats + ["y_gold", "y_xp"]},
                   "z": {f: round(float(row[f]), 3) for f in cols},
                   "y_true": float(y[i])}}

# Ridge
ridge = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X[cols], y)
contrib = {f: float(ridge.coef_[k] * row[f]) for k, f in enumerate(cols)}
out["ridge"] = {"alpha": float(ridge.alpha_), "intercept": float(ridge.intercept_),
                "coef": {f: float(c) for f, c in zip(cols, ridge.coef_)},
                "contribution": contrib,
                "pred": float(ridge.intercept_ + sum(contrib.values()))}
# 규제 효과 예시: alpha 를 키우면 계수가 0 쪽으로 줄어듦
out["ridge_shrink_demo"] = {
    str(a): {f: float(c) for f, c in zip(cols, Ridge(alpha=a).fit(X[cols], y).coef_)
             if f in ("cs", "kills", "deaths")}
    for a in [1, 1e5, 1e6, 1e7]}

# LightGBM 설명용 축소 모델 (트리 3개, 잎 4개)
mini = LGBMRegressor(n_estimators=3, num_leaves=4, max_depth=2, learning_rate=0.5,
                     min_child_samples=200, verbose=-1).fit(X[cols], y)
trees = mini.booster_.dump_model()["tree_info"]


def walk(node, depth=0):
    if "leaf_value" in node:
        return {"leaf": round(node["leaf_value"], 3), "n": node.get("leaf_count")}
    return {"split": f"{cols[node['split_feature']]} <= {node['threshold']:.3f}",
            "yes": walk(node["left_child"], depth + 1),
            "no": walk(node["right_child"], depth + 1)}


out["lgbm_mini_trees"] = [walk(t["tree_structure"]) for t in trees]
out["lgbm_mini_staged"] = [float(mini.predict(row.to_frame().T, num_iteration=k)[0])
                           for k in (1, 2, 3)]
out["lgbm_mini_init"] = float(np.mean(y))

# 실제 최종 LightGBM (전체 데이터) – 트리 수에 따른 예측 변화
final = LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63,
                      min_child_samples=200, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.8, reg_lambda=1.0, n_jobs=2, random_state=42,
                      verbose=-1).fit(X[cols], y)
out["lgbm_final_staged"] = {k: float(final.predict(row.to_frame().T, num_iteration=k)[0])
                            for k in (1, 10, 50, 100, 300, 600)}

# 비선형성 근거: deaths z 구간별 평균 타겟 (선형이면 일정 간격)
bins = np.array([-1.5, -0.5, 0.5, 1.5, 2.5, 4])
d = X["deaths"].clip(-1.5, 4)
out["nonlinear_deaths"] = {f"{bins[k]}~{bins[k+1]}": float(y[(d >= bins[k]) & (d < bins[k+1])].mean())
                           for k in range(len(bins) - 1)}

json.dump(out, open(RESULTS / "model_examples.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2, default=str)
print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
