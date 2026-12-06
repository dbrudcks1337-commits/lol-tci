"""보고서용 그림: 타겟 선정, 모델 비교, 피처 중요도"""
import numpy as np
import pandas as pd

import plot_style as ps
from common import FIGS, LANES, RESULTS

ps.setup()
plt = ps.plt


def fig_target():
    t = pd.read_csv(RESULTS / "target_selection.csv")
    cands = ["gold", "xp", "dmg", "gold+xp", "gold+dmg", "gold+xp+dmg"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 2]})
    m = t[t.data == "mid21k"].set_index("target").loc[cands]
    y = np.arange(len(cands))
    cols = [ps.ORANGE if c == "gold+xp" else ps.BLUE for c in cands]
    axes[0].barh(y, m.auc_5_20, color=cols, height=0.6)
    axes[0].errorbar(m.auc_5_20, y, xerr=[m.auc_5_20 - m.auc_ci_lo, m.auc_ci_hi - m.auc_5_20],
                     fmt="none", ecolor=ps.TEXT, lw=1, capsize=3)
    axes[0].set_yticks(y, cands); axes[0].invert_yaxis(); axes[0].set_xlim(0.55, 0.63)
    axes[0].set_xlabel("승패 AUC (5~20분 평균, 95% CI)")
    axes[0].set_title("MIDDLE · 21,575게임", loc="left")
    for yi, v in zip(y, m.auc_5_20):
        axes[0].text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=9, color=ps.TEXT)

    s = t[t.data == "sample30"]
    w = 0.13
    for i, c in enumerate(cands):
        v = s[s.target == c].set_index("lane").loc[LANES]
        axes[1].bar(np.arange(4) + (i - 2.5) * w, v.auc_5_20, width=w - 0.02,
                    color=ps.SERIES[i], label=c)
    axes[1].set_xticks(range(4), LANES); axes[1].set_ylim(0.45, 0.8)
    axes[1].axhline(0.5, color=ps.TEXT2, lw=0.8, ls="--")
    axes[1].set_ylabel("승패 AUC (5~20분 평균)")
    axes[1].set_title("4개 라인 · 30게임 (후보 간 95% CI 대부분 중첩)", loc="left")
    axes[1].legend(ncol=6, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIGS / "fig_target_selection.png"); plt.close(fig)


def fig_models():
    a = pd.read_csv(RESULTS / "model_comparison_sample30.csv")
    b = pd.read_csv(RESULTS / "model_comparison_mid21k.csv")
    models = ["Linear", "Ridge", "Lasso", "DecisionTree", "RandomForest",
              "XGBoost", "LightGBM", "MLP"]
    groups = [("TOP", a), ("JUNGLE", a), ("MIDDLE", a), ("BOTTOM", a), ("MIDDLE (21k)", b)]
    fig, ax = plt.subplots(figsize=(12, 4))
    w = 0.1
    for i, m in enumerate(models):
        vals = []
        for name, df in groups:
            lane = name.split()[0]
            vals.append(df[(df.lane == lane) & (df.model == m)].RMSE.iloc[0])
        ax.bar(np.arange(len(groups)) + (i - 3.5) * w, vals, width=w - 0.015,
               color=ps.SERIES[i], label=m)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("RMSE (z 단위, 낮을수록 좋음)")
    ax.set_title("라인별 모델 RMSE 비교 (GroupKFold 5, 게임 단위 분할)", loc="left")
    ax.legend(ncol=8, fontsize=8, loc="upper left"); ax.set_ylim(0, 0.8)
    fig.tight_layout(); fig.savefig(FIGS / "fig_model_comparison.png"); plt.close(fig)


def fig_importance():
    imp = pd.concat([pd.read_csv(RESULTS / "feature_importance_sample30.csv"),
                     pd.read_csv(RESULTS / "feature_importance_mid21k.csv")])
    r = imp[imp.model == "Ridge"]
    panels = [("sample30", l) for l in LANES] + [("mid21k", "MIDDLE")]
    fig, axes = plt.subplots(1, 5, figsize=(16, 4.6))
    for ax, (d, lane) in zip(axes, panels):
        x = r[(r.data == d) & (r.lane == lane) & (r.feature != "minute")]
        x = x.reindex(x.value.abs().sort_values().index)
        ax.barh(x.feature, x.value, color=[ps.BLUE if v > 0 else ps.ORANGE for v in x.value],
                height=0.6)
        ax.axvline(0, color=ps.TEXT2, lw=0.8)
        ax.set_title(f"{lane}" + (" (21k)" if d == "mid21k" else " (30)"), loc="left")
        ax.tick_params(axis="y", labelsize=8)
    axes[2].set_xlabel("Ridge 표준화 계수 (파랑 +, 주황 −)")
    fig.tight_layout(); fig.savefig(FIGS / "fig_feature_coef.png"); plt.close(fig)


if __name__ == "__main__":
    fig_target(); fig_models(); fig_importance()
    print("figures saved")
