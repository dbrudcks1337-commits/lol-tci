"""
타겟 변수(y) 선정 실험
---------------------
evaluate_y.py 의 아이디어(블루/레드 지표 비교 → 승패 예측 정확도)를
'라인 단위 + 분 단위'로 확장한다.

- 후보: gold, xp, dmg, gold+xp, gold+dmg, gold+xp+dmg
  두 개 이상 합칠 때는 분 단위 z-score 정규화 후 합산(단위가 다른 지표의 정보 손실 방지)
- 평가 구간: 5~20분. 모든 게임이 20분 이상이므로 표본이 동일하고,
  게임 종료 직전의 '승리 보상'(포탑/넥서스 골드·경험치)이 섞이는 누수를 피한다.
- 지표: 라인 격차 Δy = y_blue - y_red 의 부호로 블루 승리를 맞힌 정확도,
  Δy 를 점수로 본 ROC-AUC (분별 계산 후 평균)
- 불확실성: 게임 단위 부트스트랩 95% CI, gold 대비 paired 차이 CI
- 참고: 게임 종료 시점(match 데이터) 기준 정확도도 함께 산출 → 누수 효과 확인
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import LANES, MID21K_PATH, RESULTS, load_sample, load_mid21k, zscore_by_minute

MINUTES = list(range(5, 21))
CANDS = {
    "gold": ["y_gold"], "xp": ["y_xp"], "dmg": ["y_dmg"],
    "gold+xp": ["y_gold", "y_xp"], "gold+dmg": ["y_gold", "y_dmg"],
    "gold+xp+dmg": ["y_gold", "y_xp", "y_dmg"],
}
LANE_POS = {"TOP": ["TOP"], "JUNGLE": ["JUNGLE"], "MIDDLE": ["MIDDLE"],
            "BOTTOM": ["BOTTOM", "UTILITY"]}


def candidate_arrays(df, cands):
    """후보별 (게임 x 분) 격차 배열과 블루 승리 벡터"""
    comps = sorted({c for v in cands.values() for c in v})
    df = df[df.minute.isin(MINUTES)].copy()
    z = zscore_by_minute(df, comps)
    for name, cols in cands.items():
        df[name] = z[cols].sum(axis=1).values
    b = df[df.side == "blue"].set_index(["matchId", "minute"])
    r = df[df.side == "red"].set_index(["matchId", "minute"])
    d = (b[list(cands)] - r[list(cands)])
    win = b["win"].groupby("matchId").first().astype(bool)
    arrs = {c: d[c].unstack("minute").loc[win.index, MINUTES].to_numpy() for c in cands}
    return arrs, win.to_numpy()


def auc_matrix(scores, y):
    """scores: (n, m) → 분별 AUC (m,)"""
    n1 = y.sum(); n0 = len(y) - n1
    r = np.apply_along_axis(rankdata, 0, scores)
    return (r[y].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def evaluate(arrs, win, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    point = {c: (((a > 0) == win[:, None]).mean(), auc_matrix(a, win).mean())
             for c, a in arrs.items()}
    boots = {c: [] for c in arrs}
    n = len(win)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if win[idx].all() or (~win[idx]).all():
            continue
        for c, a in arrs.items():
            boots[c].append(auc_matrix(a[idx], win[idx]).mean())
    boots = {c: np.array(v) for c, v in boots.items()}
    rows = []
    for c in arrs:
        diff = boots[c] - boots["gold"]
        rows.append({"target": c, "acc_5_20": point[c][0], "auc_5_20": point[c][1],
                     "auc_ci_lo": np.percentile(boots[c], 2.5),
                     "auc_ci_hi": np.percentile(boots[c], 97.5),
                     "diff_vs_gold": point[c][1] - point["gold"][1],
                     "diff_ci_lo": np.percentile(diff, 2.5),
                     "diff_ci_hi": np.percentile(diff, 97.5)})
    return pd.DataFrame(rows)


def end_of_game_accuracy(match_path):
    """evaluate_y.py 방식: 게임 종료 시점 라인 합산 지표의 승패 예측 정확도(참고용)"""
    matches = json.load(open(match_path, encoding="utf-8"))
    f = {"gold": lambda p: p["goldEarned"], "xp": lambda p: p["champExperience"],
         "dmg": lambda p: p["totalDamageDealtToChampions"]}
    rows = []
    for lane, pos in LANE_POS.items():
        row = {"lane": lane}
        for name in ["gold", "xp", "dmg", "gold+xp"]:
            acc = 0
            for m in matches:
                ps = m["info"]["participants"]
                blue_win = [p["win"] for p in ps if p["teamId"] == 100][0]
                val = {}
                for t in (100, 200):
                    sel = [p for p in ps if p["teamPosition"] in pos and p["teamId"] == t]
                    if name == "gold+xp":
                        val[t] = (sum(f["gold"](p) for p in sel), sum(f["xp"](p) for p in sel))
                    else:
                        val[t] = sum(f[name](p) for p in sel)
                if name == "gold+xp":
                    g = val[100][0] - val[200][0]; x = val[100][1] - val[200][1]
                    acc += ((g / 1000 + x / 1000) > 0) == blue_win
                else:
                    acc += (val[100] > val[200]) == blue_win
            row[name] = acc / len(matches)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    out = []
    for lane in LANES:
        arrs, win = candidate_arrays(load_sample(lane), CANDS)
        r = evaluate(arrs, win, n_boot=1000)
        r.insert(0, "data", "sample30"); r.insert(0, "lane", lane)
        out.append(r)
        print(lane, "done")

    if MID21K_PATH is not None:
        mid = load_mid21k()
        mid["y_dmg"] = mid["dmg_champ"]
        arrs, win = candidate_arrays(mid, CANDS)
        r = evaluate(arrs, win, n_boot=200)
        r.insert(0, "data", "mid21k"); r.insert(0, "lane", "MIDDLE")
        out.append(r)
    elif (RESULTS / "target_selection.csv").exists():
        print("[안내] 미드 21k 데이터가 없어 기존 결과를 유지합니다.")
        prev = pd.read_csv(RESULTS / "target_selection.csv")
        out.append(prev[prev.data == "mid21k"])

    res = pd.concat(out, ignore_index=True)
    res.to_csv(RESULTS / "target_selection.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(4).to_string(index=False))

    from common import find_raw
    match_path = sys.argv[1] if len(sys.argv) > 1 else find_raw("match_0.json")
    if match_path:
        eog = end_of_game_accuracy(match_path)
        eog.to_csv(RESULTS / "target_end_of_game_reference.csv", index=False)
        print("\n[참고] 게임 종료 시점 기준 정확도\n", eog.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
