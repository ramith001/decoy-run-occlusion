import json, glob, os, numpy as np, pandas as pd, importlib, warnings
warnings.filterwarnings("ignore")
SB = os.environ.get("STATSBOMB_DATA", "statsbomb-open-data/data")
NAMES = {"9_281": "Bundesliga 2023/24", "1267_107": "AFCON 2023", "43_106": "World Cup 2022", "11_90": "La Liga 2020/21",
         "7_235": "Ligue 1 2022/23", "7_108": "Ligue 1 2021/22", "44_107": "MLS 2023", "55_282": "Euro 2024", "55_43": "Euro 2020",
         "53_315": "Women's Euro 2025", "53_106": "Women's Euro 2022", "72_107": "Women's World Cup 2023"}

def sb_rows():
    sel = json.load(open(os.environ.get("SB_SELECTION", "statsbomb_selection.json")))
    rows = []
    for comp, ids in sel.items():
        for m in ids:
            ff = f"{SB}/three-sixty/{m}.json"; ev = f"{SB}/events/{m}.json"
            if not (os.path.exists(ff) and os.path.exists(ev)): continue
            try:
                frames = {f["event_uuid"]: f for f in json.load(open(ff))}
                events = json.load(open(ev))
            except ValueError:
                continue
            for e in events:
                f = frames.get(e["id"])
                if f is None or "location" not in e or e["type"]["name"] not in ("Pass", "Carry", "Ball Receipt*", "Shot", "Dribble"): continue
                if e["team"]["id"] != e["possession_team"]["id"]: continue
                if e["location"][0] < 120 - 35 * 120 / 105: continue
                n_def = sum(1 for p in f["freeze_frame"] if not p["teammate"] and not p.get("keeper", False))
                rows.append(dict(source=NAMES[comp], match=m, def_visible=min(n_def, 10) / 10))
    return rows

def tracking_rows(source, label, ids, get):
    rows = []
    for g in ids:
        d = get(g); X, det, team, ball, role = d["X"], d["det"], d["team"], d["ball"], d["role"]
        slot = {p: i for i, p in enumerate(d["pid"])}
        pidx = np.array([slot.get(p, -1) for p in d["poss_pid"]])
        gk = {t: [k for k in range(len(team)) if team[k] == t and role[k] == "GK"] for t in (0, 1)}
        for f in range(0, len(X), 5):
            p = pidx[f]
            if p < 0 or np.isnan(ball[f, 0]): continue
            dfd = 1 - team[p]
            g_on = [k for k in gk[dfd] if not np.isnan(X[f, k, 0])]
            if not g_on: continue
            goal_x = 52.5 * np.sign(X[f, g_on[0], 0])
            if abs(ball[f, 0] - goal_x) > 35: continue
            out = [k for k in range(len(team)) if team[k] == dfd and role[k] != "GK" and not np.isnan(X[f, k, 0])]
            if len(out) < 8: continue
            rows.append(dict(source=label, match=g, def_visible=det[f, out].mean()))
    return rows

if __name__ == "__main__":
    from load import load_match, match_ids as sc_ids
    import pff
    R = pd.DataFrame(sb_rows()
        + tracking_rows("sc", "A-League 2024/25 (SkillCorner)", sc_ids(), load_match)
        + tracking_rows("pff", "World Cup 2022 (PFF)", pff.match_ids(), lambda g: pff.load_game(g)[0]))
    R.to_pickle("coverage_360.pkl")
    T = R.groupby("source").agg(matches=("match", "nunique"), moments=("def_visible", "size"), defenders_visible=("def_visible", "mean"))
    print(T.sort_values("defenders_visible").round(3).to_string())
