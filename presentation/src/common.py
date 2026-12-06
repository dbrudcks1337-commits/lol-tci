"""공통 설정 및 데이터 로딩/정규화 유틸리티"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
for p in (RESULTS, FIGS):
    p.mkdir(exist_ok=True)

LANES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM"]
MIN_MINUTE, MAX_MINUTE = 5, 40
MIN_OBS_PER_MINUTE = 10          # 분별 z-score 산출에 필요한 최소 관측치
GOLD_EPS = 100                   # ΔGold 동점 구간 임계값(논문과 동일)

# 최종 타겟: 누적 골드 + 누적 경험치 (분 단위 z-score 후 합산 → 재정규화)
TARGET_NAME = "gold+xp"
TARGET_COMPONENTS = ["y_gold", "y_xp"]

# 라인별 피처 (모두 누적 지표). 타겟 구성요소(xp)는 자기참조 방지를 위해 제외.
FEATURES = {
    "TOP": ["kills", "deaths", "assists", "solo_kills", "solo_deaths", "cs",
            "dmg_champ", "dmg_taken", "cc_time", "plates", "turret_td"],
    "JUNGLE": ["kills", "deaths", "assists", "kill_part", "obj_ka", "obj_part",
               "jungle_cs", "dmg_champ", "dmg_taken", "cc_time",
               "wards_placed", "wards_killed"],
    "MIDDLE": ["kills", "deaths", "assists", "solo_kills", "solo_deaths", "obj_ka",
               "dmg_champ", "dmg_taken", "cs", "cc_time", "kill_part", "obj_part"],
    "BOTTOM": ["kills", "deaths", "assists", "solo_kills", "solo_deaths", "kill_part",
               "obj_ka", "cs", "dmg_champ", "dmg_taken", "cc_time",
               "wards_placed", "wards_killed", "plates"],
}

# 교수님 2026 미드 데이터 컬럼 → 본 프로젝트 컬럼명
MID21K_RENAME = {
    "solo_kill_mid": "solo_kills", "solo_death_mid": "solo_deaths",
    "objective_part": "obj_ka", "damage_to_champ": "dmg_champ",
    "damage_taken": "dmg_taken", "cs_total": "cs",
    "kill_participation": "kill_part", "objective_part_share": "obj_part",
    "player_total_gold": "y_gold",
}


def _first_existing(cands):
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    return None


def find_raw(name):
    """원본 파일 위치 탐색: 프로젝트 data/ → 프로젝트 상위 폴더(예: Downloads)"""
    return _first_existing([DATA / name, ROOT.parent / name])


def find_mid21k():
    """교수님 2026 미드 분 단위 데이터 위치 탐색 (없으면 None → 미드 21k 단계 생략)"""
    import os
    fname = "mid_tci_minute_level_2026.csv.gz"
    cands = [os.environ.get("MID21K_PATH"), DATA / fname,
             ROOT.parent / "Lol-20261130T022324Z-1-001/Lol/lol_2026/output_2026" / fname]
    cands += sorted(ROOT.parent.glob(f"Lol*/**/{fname}"))
    cands.append(Path("/mnt/user-data/uploads/Downloads/Lol-20261130T022324Z-1-001/"
                      "Lol/lol_2026/output_2026") / fname)
    return _first_existing(cands)


MID21K_PATH = find_mid21k()


def load_sample(lane):
    """30게임 샘플(4개 라인) 분 단위 데이터"""
    df = pd.read_csv(DATA / f"{lane.lower()}_minute.csv")
    df = df[df.minute.between(MIN_MINUTE, MAX_MINUTE)]
    cnt = df.groupby("minute").size()
    df = df[df.minute.isin(cnt[cnt >= MIN_OBS_PER_MINUTE].index)]
    return df.reset_index(drop=True)


def load_mid21k(path=None):
    """교수님 2026 미드 21,575게임 분 단위 데이터 (원값 컬럼만 사용)"""
    cols = ["matchId", "side", "minute", "patch", "win", "championName", "puuid",
            "challenger", "kills", "assists", "deaths", "solo_kill_mid",
            "solo_death_mid", "objective_part", "damage_to_champ", "damage_taken",
            "xp", "cs_total", "cc_time", "kill_participation",
            "objective_part_share", "player_total_gold"]
    path = path or MID21K_PATH
    if path is None:
        raise FileNotFoundError("mid_tci_minute_level_2026.csv.gz 를 찾지 못했습니다. "
                                "data/ 에 넣거나 환경변수 MID21K_PATH 를 지정하세요.")
    df = pd.read_csv(path, usecols=cols).rename(columns=MID21K_RENAME)
    df["y_xp"] = df["xp"]
    df["champion"] = df.pop("championName")
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    return df


def zscore_by_minute(df, cols):
    g = df.groupby("minute")[cols]
    mu, sd = g.transform("mean"), g.transform("std", ddof=0)
    return ((df[cols] - mu) / sd.replace(0, np.nan)).fillna(0.0).astype("float32")


def add_target(df):
    """y = z( z(gold) + z(xp) ) — 분 단위 정규화된 골드+경험치"""
    z = zscore_by_minute(df, TARGET_COMPONENTS)
    tmp = df[["minute"]].copy()
    tmp["s"] = z.sum(axis=1)
    df["y"] = zscore_by_minute(tmp, ["s"])["s"].values
    return df


def pair_blue_red(df, cols):
    """(matchId, minute) 단위로 블루-레드 격차를 만든다."""
    b = df[df.side == "blue"].set_index(["matchId", "minute"])
    r = df[df.side == "red"].set_index(["matchId", "minute"])
    d = b[cols] - r[cols]
    d["blueWin"] = b["win"].astype(bool)
    return d.dropna().reset_index()
