import json, numpy as np, pandas as pd, os, orjson
from load import load_match, match_ids
DEF = {"CB", "LCB", "RCB", "LB", "RB", "LWB", "RWB"}
SC20 = os.environ.get("SC2020", "sc2020")

def summarise(rows):
    r = pd.DataFrame(rows)
    return r

def sc2020(mid):
    m = json.load(open(f"{SC20}/{mid}_match.json"))
    frames = orjson.loads(open(f"{SC20}/{mid}_structured.json", "rb").read())
    home = m["home_team"]["id"]
    info = {p["trackable_object"]: (0 if p["team_id"] == home else 1, p["player_role"]["acronym"]) for p in m["players"]}
    ball = m["ball"]["trackable_object"]
    gk = {t: [o for o, (tt, r) in info.items() if tt == t and r == "GK"] for t in (0, 1)}
    backs = {t: [o for o, (tt, r) in info.items() if tt == t and r in DEF] for t in (0, 1)}
    # which side each team defends, per period, from goalkeeper positions
    side = {}
    for p in (1, 2):
        for t in (0, 1):
            xs = [o["x"] for f in frames if f["period"] == p for o in f["data"] if o.get("trackable_object") in gk[t]]
            side[(p, t)] = np.sign(np.mean(xs)) if xs else 0
    rows = []
    for f in frames:
        g = f["possession"]["group"]; p = f["period"]
        if g not in ("home team", "away team") or not f["data"] or p not in (1, 2):
            continue
        att = 0 if g == "home team" else 1; dfd = 1 - att
        objs = {o.get("trackable_object"): o for o in f["data"]}
        b = objs.get(ball)
        if b is None:
            continue
        goal_x = 52.5 * side[(p, dfd)]
        if side[(p, dfd)] == 0 or abs(b["x"] - goal_x) > 35:
            continue
        vis = np.mean([o in objs for o in backs[dfd]]) if backs[dfd] else np.nan
        n_out = sum(1 for o, v in objs.items() if o != ball and (o in info or "group_name" in v))
        rows.append(dict(match=mid, back_visible=vis, outfield_visible=min(n_out, 22) / 22))
    return rows

def aleague(mid):
    d = load_match(mid)
    X, det, team, role, ball = d["X"], d["det"], d["team"], d["role"], d["ball"]
    home = d["meta"]["home_team"]["id"]
    pidx = {p: i for i, p in enumerate(d["pid"])}
    poss_team = np.array([team[pidx[p]] if p in pidx else -1 for p in d["poss_pid"]])
    backs = {t: [i for i in range(len(team)) if team[i] == t and role[i] in DEF] for t in (0, 1)}
    gk = {t: [i for i in range(len(team)) if team[i] == t and role[i] == "GK"] for t in (0, 1)}
    rows = []
    for f in range(0, len(X), 5):
        at = poss_team[f]
        if at < 0 or np.isnan(ball[f, 0]): continue
        dfd = 1 - at
        on = [i for i in backs[dfd] if not np.isnan(X[f, i, 0])]
        g = [i for i in gk[dfd] if not np.isnan(X[f, i, 0])]
        if not on or not g: continue
        goal_x = 52.5 * np.sign(X[f, g[0], 0])
        if abs(ball[f, 0] - goal_x) > 35: continue
        live = ~np.isnan(X[f, :, 0])
        rows.append(dict(match=mid, back_visible=det[f, on].mean(), outfield_visible=det[f, live].mean()))
    return rows

if __name__ == "__main__":
    ids20 = sorted({f.split("_")[0] for f in os.listdir(SC20)})
    A = pd.DataFrame([r for m in match_ids() for r in aleague(m)])
    E = pd.DataFrame([r for m in ids20 for r in sc2020(m)])
    for name, R in (("A-League 2024/25 (20 matches)", A), ("Top European leagues 2019/20 (9 matches)", E)):
        pm = R.groupby("match")[["back_visible", "outfield_visible"]].mean()
        print(name, "frames", len(R))
        print("  back line on camera, ball in defending third: mean %.3f, match range %.3f to %.3f" % (pm.back_visible.mean(), pm.back_visible.min(), pm.back_visible.max()))
        print("  all players on camera, same frames:            mean %.3f" % pm.outfield_visible.mean())
        print("  share of frames with whole back line visible:  %.3f" % (R.back_visible == 1).mean())
