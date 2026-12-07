"""
TCI 활용 분석
------------
최종 모델의 OOF(교차검증 밖) 예측값을 TCI 로 사용한다. (자기 게임을 학습에 쓰지 않은 값)

1) 게임 평균 TCI (코드 변수명 MCI): 게임 내 분 단위 TCI 평균을 전체 기준 평균 1, 표준편차 1로 변환
2) 타당성
   - 챌린저 vs 비챌린저 판별: 한쪽만 챌린저인 게임에서 챌린저의 MCI가 더 높은 비율
   - 승패: ΔMCI 의 승패 AUC, MCI 10분위별 승률
3) 신뢰성: 플레이어 split-half 상관(Spearman-Brown 보정)
4) 소환사 등급: 경험적 베이즈 축소(shrinkage) 평균 MCI → S/A/B/C/D
5) 4개 라인(30게임): 라인별 ΔMCI 승패 정확도, 라인 합산 정확도, 예시 게임 타임라인
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import roc_auc_score

import plot_style as ps
from common import FIGS, LANES, RESULTS

ps.setup()
plt = ps.plt
SEED = 42


FINAL_MODEL = {"sample30": "Ridge", "mid21k": "LightGBM"}


def best_model(data, lane):
    """최종 모델: 소표본(30게임)은 Ridge, 대표본(21k)은 LightGBM (README 3.1 참고)"""
    return FINAL_MODEL[data]


def mci_table(oof, pred):
    g = (oof.groupby(["matchId", "side"])
            .agg(tci=(pred, "mean"), win=("win", "first"), puuid=("puuid", "first"),
                 champion=("champion", "first"), challenger=("challenger", "first"),
                 minutes=("minute", "count"))
            .reset_index())
    g["MCI"] = 1 + (g["tci"] - g["tci"].mean()) / g["tci"].std()
    g["win"] = g["win"].astype(bool)
    g["challenger"] = g["challenger"].astype(bool)
    return g


def game_pairs(g):
    b = g[g.side == "blue"].set_index("matchId")
    r = g[g.side == "red"].set_index("matchId")
    return b.join(r, lsuffix="_B", rsuffix="_R", how="inner")


def split_half(players_games, min_games=20, reps=100):
    rng = np.random.default_rng(SEED)
    elig = players_games.groupby("puuid").filter(lambda x: len(x) >= min_games)
    rs = []
    for _ in range(reps):
        a, b = [], []
        for _, x in elig.groupby("puuid"):
            v = rng.permutation(x["MCI"].to_numpy())
            h = len(v) // 2
            a.append(v[:h].mean()); b.append(v[h:2 * h].mean())
        rs.append(np.corrcoef(a, b)[0, 1])
    r = float(np.mean(rs))
    return r, 2 * r / (1 + r), elig.puuid.nunique()


def shrink_players(side, min_games=20):
    p = side.groupby("puuid").agg(n=("MCI", "size"), mean=("MCI", "mean"),
                                  sd=("MCI", "std"), winrate=("win", "mean")).reset_index()
    p = p[p.n >= min_games].copy()
    within = (p.sd ** 2 / p.n).mean()
    tau2 = max(p["mean"].var() - within, 1e-6)
    grand = p["mean"].mean()
    p["shrink_w"] = tau2 / (tau2 + p.sd ** 2 / p.n)
    p["MCI_shrunk"] = grand + p.shrink_w * (p["mean"] - grand)
    q = p["MCI_shrunk"].quantile([0.1, 0.3, 0.7, 0.9]).to_numpy()
    p["tier"] = pd.cut(p["MCI_shrunk"], [-np.inf, *q, np.inf], labels=list("DCBAS"))
    return p, tau2


def mid21k_analysis(summary):
    model = best_model("mid21k", "MIDDLE")
    oof = pd.read_csv(RESULTS / "oof_mid21k_middle.csv.gz")
    g = mci_table(oof, f"pred_{model}")
    g.to_csv(RESULTS / "mci_mid21k.csv.gz", index=False)
    pr = game_pairs(g)

    # (a) 챌린저 판별
    one = pr[pr.challenger_B != pr.challenger_R]
    ch_mci = np.where(one.challenger_B, one.MCI_B, one.MCI_R)
    op_mci = np.where(one.challenger_B, one.MCI_R, one.MCI_B)
    k = int((ch_mci > op_mci).sum())
    bt = binomtest(k, len(one), 0.5)
    ch_win = np.where(one.challenger_B, one.win_B, one.win_R).mean()

    # (b) 승패
    auc_win = roc_auc_score(pr.win_B, pr.MCI_B - pr.MCI_R)
    acc_win = float(((pr.MCI_B > pr.MCI_R) == pr.win_B).mean())
    g["decile"] = pd.qcut(g["MCI"], 10, labels=False) + 1
    dec = g.groupby("decile").agg(MCI=("MCI", "mean"), winrate=("win", "mean")).reset_index()
    dec.to_csv(RESULTS / "mci_decile_winrate_mid21k.csv", index=False)

    # (c) 플레이어(챌린저 PUUID) 단위
    side = g[g.challenger]
    r_half, r_sb, n_half = split_half(side)
    players, tau2 = shrink_players(side)
    players.to_csv(RESULTS / "player_profile_mid21k.csv", index=False)
    rho_wr = spearmanr(players["MCI_shrunk"], players["winrate"])
    tiers = (players.groupby("tier", observed=True)
                    .agg(players=("puuid", "size"), MCI_shrunk=("MCI_shrunk", "mean"),
                         winrate=("winrate", "mean"), games=("n", "sum"))
                    .reindex(list("SABCD")).reset_index())
    tiers.to_csv(RESULTS / "tier_table_mid21k.csv", index=False)

    summary["mid21k"] = {
        "final_model": model, "games": int(pr.shape[0]),
        "one_side_challenger_games": int(len(one)),
        "P(challenger MCI > opponent MCI)": k / len(one), "binom_p": bt.pvalue,
        "challenger_actual_winrate_in_those_games": float(ch_win),
        "AUC_win_dMCI": float(auc_win), "acc_win_dMCI": acc_win,
        "split_half_r": r_half, "spearman_brown": r_sb, "split_half_players": int(n_half),
        "players_20plus": int(len(players)), "tau2": tau2,
        "spearman_MCIshrunk_winrate": float(rho_wr.statistic),
        "spearman_p": float(rho_wr.pvalue),
    }

    # 그림 1: 소환사 프로파일 (평균 vs 기복)
    p50 = players[players.n >= 50]
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(p50["mean"], p50["sd"], c=p50["winrate"], cmap="Blues",
                    s=12 + p50["n"] / 4, edgecolor="white", linewidth=0.8, vmin=0.4, vmax=0.65)
    ax.axvline(1, color=ps.TEXT2, lw=1, ls="--")
    cb = fig.colorbar(sc, ax=ax, shrink=0.8); cb.set_label("승률")
    ax.set_xlabel("게임 평균 TCI의 평균 (기여 수준, 1 = 평균)"); ax.set_ylabel("게임 평균 TCI의 표준편차 (기복)")
    ax.set_title(f"챌린저 소환사(미드) TCI 프로파일 (50게임 이상, n={len(p50)})", loc="left")
    fig.tight_layout(); fig.savefig(FIGS / "fig_mid21k_player_profile.png"); plt.close(fig)

    # 그림 2: MCI 10분위별 승률
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(dec["decile"], dec["winrate"] * 100, color=ps.BLUE, width=0.7)
    ax.axhline(50, color=ps.TEXT2, lw=1, ls="--")
    for x, v in zip(dec["decile"], dec["winrate"] * 100):
        if x in (1, 5, 10):
            ax.text(x, v + 1, f"{v:.0f}%", ha="center", color=ps.TEXT, fontsize=9)
    ax.set_xticks(range(1, 11)); ax.set_xlabel("게임 평균 TCI 10분위 (1=하위 10%)")
    ax.set_ylabel("승률 (%)"); ax.set_ylim(0, 100)
    ax.set_title("게임 평균 TCI 10분위별 실제 승률 (미드 21,575게임)", loc="left")
    fig.tight_layout(); fig.savefig(FIGS / "fig_mid21k_decile_winrate.png"); plt.close(fig)


def sample30_analysis(summary):
    out = {}
    lane_pairs = {}
    for lane in LANES:
        model = best_model("sample30", lane)
        oof = pd.read_csv(RESULTS / f"oof_sample30_{lane.lower()}.csv.gz")
        g = mci_table(oof, f"pred_{model}")
        pr = game_pairs(g)
        lane_pairs[lane] = pr
        out[lane] = {"final_model": model,
                     "acc_win_dMCI": float(((pr.MCI_B > pr.MCI_R) == pr.win_B).mean()),
                     "AUC_win_dMCI": float(roc_auc_score(pr.win_B, pr.MCI_B - pr.MCI_R))}
    tot = sum(lane_pairs[l].MCI_B - lane_pairs[l].MCI_R for l in LANES)
    win = lane_pairs["TOP"].win_B
    out["SUM_4LANES"] = {"acc_win_dMCI": float(((tot > 0) == win).mean()),
                         "AUC_win_dMCI": float(roc_auc_score(win, tot))}
    summary["sample30"] = out

    # 그림 3: 예시 게임의 라인별 분 단위 TCI
    match_id = lane_pairs["TOP"].index[0]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, lane in zip(axes, LANES):
        model = out[lane]["final_model"]
        oof = pd.read_csv(RESULTS / f"oof_sample30_{lane.lower()}.csv.gz")
        x = oof[oof.matchId == match_id]
        for side, col in (("blue", ps.BLUE), ("red", ps.ORANGE)):
            s = x[x.side == side].sort_values("minute")
            ax.plot(s.minute, s[f"pred_{model}"], color=col, label=side.capitalize())
        ax.axhline(0, color=ps.TEXT2, lw=0.8)
        ax.set_title(lane, loc="left"); ax.set_xlabel("분")
    axes[0].set_ylabel("TCI (z)")
    axes[0].legend(loc="upper left")
    win_side = "블루" if lane_pairs["TOP"].loc[match_id, "win_B"] else "레드"
    fig.suptitle(f"예시 게임 {match_id} 라인별 TCI 추이 (승리: {win_side})",
                 x=0.01, ha="left", fontweight="bold", color=ps.TEXT)
    fig.tight_layout(); fig.savefig(FIGS / "fig_sample30_example_timeline.png"); plt.close(fig)


def main():
    path = RESULTS / "application_summary.json"
    summary = json.load(open(path, encoding="utf-8")) if path.exists() else {}
    sample30_analysis(summary)
    if (RESULTS / "oof_mid21k_middle.csv.gz").exists():
        mid21k_analysis(summary)
    else:
        print("[안내] oof_mid21k_middle.csv.gz 가 없어 미드 21k 활용 분석을 건너뜁니다. "
              "(python train_models.py mid21k 먼저 실행)")
    with open(RESULTS / "application_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))
    if (RESULTS / "tier_table_mid21k.csv").exists():
        print(pd.read_csv(RESULTS / "tier_table_mid21k.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
