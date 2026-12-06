"""
4대 라인(TOP / JUNGLE / MIDDLE / BOTTOM) 분 단위 TCI 피처 추출기
------------------------------------------------------------------
data_process_sample.py 의 구조(get_default_match_data → get_xxx_feature)를
그대로 따르되, 다음을 일반화했다.

1) 피처 방식 통일: 모든 피처는 "누적(cumulative)" 값이다.
   - participantFrames 의 누적 스탯(xp, cs, 데미지, CC 시간)
   - 이벤트(킬/데스/어시스트/솔로킬/오브젝트/와드/포탑)는 0분부터 누적 카운트
   - 관여율(killPart, objPart)만 누적 카운트의 비율(논문과 동일)
   격차(gap)는 피처가 아니라 '평가 단계'에서만 (블루-레드)로 계산한다.

2) BOTTOM 은 ADC(BOTTOM)+SPT(UTILITY) 듀오를 하나의 단위로 본다.
   카운트형 피처는 두 명의 합, 관여율은 '듀오 중 한 명이라도 관여한 이벤트' 비율.
   솔로킬은 '듀오 킬'(듀오 외 아군 어시스트 없이 상대 듀오를 처치)로 확장.

3) 타겟 후보(gold, xp, dmg 의 원값)는 별도 컬럼(y_*)으로 저장하여
   이후 단계에서 피처와 섞이지 않도록 한다.

출력: 라인별 long-format CSV (행 = 게임 x 진영 x 분)
사용: python extract_features.py --match match_0.json --timeline timeline_0.json \
        --challengers puuid_challengers.txt --out ../data
"""
import argparse
import json
from pathlib import Path

import pandas as pd

LANE_POS = {
    "TOP": ["TOP"],
    "JUNGLE": ["JUNGLE"],
    "MIDDLE": ["MIDDLE"],
    "BOTTOM": ["BOTTOM", "UTILITY"],
}
ELITE = {"DRAGON", "RIFTHERALD", "BARON_NASHOR", "HORDE", "ATAKHAN"}

# 라인별로 최종 피처 후보군에 넣을 컬럼 (도메인 지식/선행연구 근거는 README 참고)
LANE_FEATURES = {
    "TOP": ["kills", "deaths", "assists", "solo_kills", "solo_deaths", "cs", "xp",
            "dmg_champ", "dmg_taken", "cc_time", "plates", "turret_td"],
    "JUNGLE": ["kills", "deaths", "assists", "kill_part", "obj_ka", "obj_part",
               "jungle_cs", "xp", "dmg_champ", "dmg_taken", "cc_time",
               "wards_placed", "wards_killed"],
    "MIDDLE": ["kills", "deaths", "assists", "solo_kills", "solo_deaths", "obj_ka",
               "dmg_champ", "dmg_taken", "xp", "cs", "cc_time", "kill_part", "obj_part"],
    "BOTTOM": ["kills", "deaths", "assists", "solo_kills", "solo_deaths", "kill_part",
               "obj_ka", "cs", "xp", "dmg_champ", "dmg_taken", "cc_time",
               "wards_placed", "wards_killed", "plates"],
}


def get_default_match_data(match, challengers):
    """data_process_sample.get_default_match_data 와 같은 역할: 라인별 participantId 매핑."""
    info = match["info"]
    p0 = info["participants"][0]
    blue_win = p0["win"] if p0["teamId"] == 100 else (not p0["win"])
    lanes = {lane: {"blue": [], "red": []} for lane in LANE_POS}
    meta = {}
    for p in info["participants"]:
        side = "blue" if p["teamId"] == 100 else "red"
        for lane, poss in LANE_POS.items():
            if p["teamPosition"] in poss:
                lanes[lane][side].append(p["participantId"])
        meta[p["participantId"]] = {
            "puuid": p["puuid"],
            "challenger": p["puuid"] in challengers,
            "champion": p["championName"],
            "teamId": p["teamId"],
        }
    return {
        "matchId": match["metadata"]["matchId"],
        "gameDurationSec": info["gameDuration"],
        "gameVersion": info.get("gameVersion", ""),
        "blueWin": blue_win,
        "lanes": lanes,
        "meta": meta,
    }


def extract_lane_rows(match, timeline, base, lane):
    """한 게임의 특정 라인에 대해 분 단위 누적 피처 행을 만든다."""
    pid_team = {pid: m["teamId"] for pid, m in base["meta"].items()}
    groups = base["lanes"][lane]
    if not groups["blue"] or not groups["red"]:
        return []
    G = {"blue": set(groups["blue"]), "red": set(groups["red"])}
    opp = {"blue": "red", "red": "blue"}
    team_of_side = {"blue": 100, "red": 200}

    keys = ["kills", "deaths", "assists", "solo_kills", "solo_deaths", "kp_events",
            "obj_ka", "plates", "turret_td", "wards_placed", "wards_killed"]
    c = {s: {k: 0 for k in keys} for s in G}
    team_kills = {100: 0, 200: 0}
    team_obj = {100: 0, 200: 0}

    rows = []
    for minute, frame in enumerate(timeline["info"]["frames"]):
        for ev in frame.get("events", []):
            t = ev.get("type")
            if t == "CHAMPION_KILL":
                killer, victim = ev.get("killerId", 0), ev.get("victimId", 0)
                assists = set(ev.get("assistingParticipantIds", []) or [])
                kteam = pid_team.get(killer)
                if kteam:
                    team_kills[kteam] += 1
                for s in G:
                    g = G[s]
                    c[s]["kills"] += int(killer in g)
                    c[s]["deaths"] += int(victim in g)
                    c[s]["assists"] += len(assists & g)
                    if killer in g or assists & g:
                        c[s]["kp_events"] += 1
                    # 솔로킬(듀오는 듀오킬): 라인 그룹 외 아군 관여 없이 상대 라인 그룹 처치
                    if killer in g and victim in G[opp[s]] and assists <= g:
                        c[s]["solo_kills"] += 1
                    if victim in g and killer in G[opp[s]] and assists <= G[opp[s]]:
                        c[s]["solo_deaths"] += 1
            elif t == "ELITE_MONSTER_KILL" and ev.get("monsterType") in ELITE:
                killer = ev.get("killerId", 0)
                assists = set(ev.get("assistingParticipantIds", []) or [])
                kteam = pid_team.get(killer) or ev.get("killerTeamId")
                if kteam in team_obj:
                    team_obj[kteam] += 1
                for s in G:
                    if killer in G[s] or assists & G[s]:
                        c[s]["obj_ka"] += 1
            elif t == "TURRET_PLATE_DESTROYED":
                for s in G:
                    c[s]["plates"] += int(ev.get("killerId", 0) in G[s])
            elif t == "BUILDING_KILL" and ev.get("buildingType") == "TOWER_BUILDING":
                assists = set(ev.get("assistingParticipantIds", []) or [])
                for s in G:
                    if ev.get("killerId", 0) in G[s] or assists & G[s]:
                        c[s]["turret_td"] += 1
            elif t == "WARD_PLACED":
                for s in G:
                    c[s]["wards_placed"] += int(ev.get("creatorId", 0) in G[s])
            elif t == "WARD_KILL":
                for s in G:
                    c[s]["wards_killed"] += int(ev.get("killerId", 0) in G[s])

        pf = frame["participantFrames"]
        for s in G:
            pids = sorted(G[s])
            fr = [pf[str(p)] for p in pids]
            tk, to = team_kills[team_of_side[s]], team_obj[team_of_side[s]]
            win = base["blueWin"] if s == "blue" else (not base["blueWin"])
            row = {
                "matchId": base["matchId"], "side": s, "minute": minute,
                "gameDurationSec": base["gameDurationSec"],
                "gameVersion": base["gameVersion"], "win": win,
                "puuid": "|".join(base["meta"][p]["puuid"] for p in pids),
                "champion": "|".join(base["meta"][p]["champion"] for p in pids),
                "challenger": any(base["meta"][p]["challenger"] for p in pids),
                # --- 누적 피처 ---
                "kills": c[s]["kills"], "deaths": c[s]["deaths"], "assists": c[s]["assists"],
                "solo_kills": c[s]["solo_kills"], "solo_deaths": c[s]["solo_deaths"],
                "obj_ka": c[s]["obj_ka"], "plates": c[s]["plates"],
                "turret_td": c[s]["turret_td"],
                "wards_placed": c[s]["wards_placed"], "wards_killed": c[s]["wards_killed"],
                "kill_part": c[s]["kp_events"] / tk if tk else 0.0,
                "obj_part": c[s]["obj_ka"] / to if to else 0.0,
                "cs": sum(f["minionsKilled"] + f["jungleMinionsKilled"] for f in fr),
                "jungle_cs": sum(f["jungleMinionsKilled"] for f in fr),
                "xp": sum(f["xp"] for f in fr),
                "dmg_champ": sum(f["damageStats"]["totalDamageDoneToChampions"] for f in fr),
                "dmg_taken": sum(f["damageStats"]["totalDamageTaken"] for f in fr),
                "cc_time": sum(f["timeEnemySpentControlled"] for f in fr),
                # --- 타겟 후보 원값 (피처와 분리 보관) ---
                "y_gold": sum(f["totalGold"] for f in fr),
                "y_xp": sum(f["xp"] for f in fr),
                "y_dmg": sum(f["damageStats"]["totalDamageDoneToChampions"] for f in fr),
            }
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    from common import DATA, find_raw
    ap.add_argument("--match", default=find_raw("match_0.json"))
    ap.add_argument("--timeline", default=find_raw("timeline_0.json"))
    ap.add_argument("--challengers", default=find_raw("puuid_challengers.txt"))
    ap.add_argument("--out", default=str(DATA))
    a = ap.parse_args()
    for k in ("match", "timeline", "challengers"):
        if getattr(a, k) is None:
            raise FileNotFoundError(f"{k} 파일을 찾지 못했습니다. 프로젝트 data/ 폴더나 "
                                    "프로젝트 바로 위 폴더(Downloads)에 두세요.")

    matches = json.load(open(a.match, encoding="utf-8"))
    timelines = json.load(open(a.timeline, encoding="utf-8"))
    challengers = set(open(a.challengers, encoding="utf-8").read().split())
    tl_by_id = {t["metadata"]["matchId"]: t for t in timelines}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    all_rows = {lane: [] for lane in LANE_POS}
    for m in matches:
        tl = tl_by_id.get(m["metadata"]["matchId"])
        if tl is None:
            continue
        base = get_default_match_data(m, challengers)
        for lane in LANE_POS:
            all_rows[lane].extend(extract_lane_rows(m, tl, base, lane))

    for lane, rows in all_rows.items():
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{lane.lower()}_minute.csv", index=False)
        print(f"{lane:7s}: games={df.matchId.nunique():3d} rows={len(df)}")


if __name__ == "__main__":
    main()
