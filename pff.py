import numpy as np, json, bz2, orjson, os, glob
PFF = os.environ.get("PFF_DATA", "pff-data")
CACHE = os.environ.get("DECOY_CACHE", "cache")

def match_ids():
    return sorted(os.path.basename(f).split(".")[0] for f in glob.glob(f"{PFF}/tracking/*.jsonl.bz2"))

def _parse(mid):
    out = f"{CACHE}/pff_{mid}.npz"
    if os.path.exists(out):
        return dict(np.load(out, allow_pickle=True))
    meta = json.load(open(f"{PFF}/metadata/{mid}.json"))
    meta = meta[0] if isinstance(meta, list) else meta
    roster = json.load(open(f"{PFF}/rosters/{mid}.json"))
    home_id = meta["homeTeam"]["id"]
    slots, team, role = {}, [], []
    for r in roster:
        t = 0 if r["team"]["id"] == home_id else 1
        key = (t, str(r["shirtNumber"]))
        if key not in slots:
            slots[key] = len(team); team.append(t); role.append("GK" if r.get("positionGroupType") == "GK" else (r.get("positionGroupType") or "X"))
    rows = []
    with bz2.open(f"{PFF}/tracking/{mid}.jsonl.bz2", "rb") as fh:
        for i, ln in enumerate(fh):
            if i % 3: continue
            rows.append(orjson.loads(ln))
    F, P = len(rows), len(team)
    X = np.full((F, P, 2), np.nan, np.float32); det = np.zeros((F, P), bool)
    ball = np.full((F, 2), np.nan, np.float32); per = np.zeros(F, np.int8)
    poss_pid = np.full(F, -1); poss_team = np.full(F, -1); dead = np.zeros(F, bool)
    for f, r in enumerate(rows):
        per[f] = r.get("period") or 0
        for t, k in ((0, "homePlayers"), (1, "awayPlayers")):
            for p in r.get(k) or []:
                j = slots.get((t, str(p["jerseyNum"])))
                if j is None: continue
                X[f, j] = (p["x"], p["y"]); det[f, j] = p.get("visibility") == "VISIBLE"
        b = r.get("balls") or []
        if b: ball[f] = (b[0]["x"], b[0]["y"])
        ge = r.get("game_event")
        if ge:
            if ge.get("game_event_type") == "OTB" and ge.get("shirt_number") is not None:
                t = 0 if ge.get("home_ball") else 1
                poss_team[f] = t
                j = slots.get((t, str(ge["shirt_number"])))
                if j is not None: poss_pid[f] = j
            elif ge.get("game_event_type") in ("OUT", "END", "OFF"):
                dead[f] = True
    d = dict(X=X, det=det, ball=ball, period=per, poss_pid=poss_pid, poss_team=poss_team, dead=dead,
             team=np.array(team), role=np.array(role), start_left=bool(meta.get("homeTeamStartLeft")),
             start_left_et=bool(meta.get("homeTeamStartLeftExtraTime")))
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(out, **d)
    return d

def load_game(mid):
    d = _parse(mid)
    X, per, team = d["X"], d["period"], d["team"]
    F = len(per)
    sl, sle = bool(d["start_left"]), bool(d["start_left_et"])
    sign_home = {1: 1 if sl else -1, 2: -1 if sl else 1, 3: 1 if sle else -1, 4: -1 if sle else 1}
    pt = d["poss_team"].astype(float); pt[pt < 0] = np.nan
    pt[d["dead"]] = -9
    s = np.full(F, np.nan); cur = np.nan
    for f in range(F):
        if pt[f] == -9: cur = np.nan
        elif not np.isnan(pt[f]): cur = pt[f]
        s[f] = cur
    pp = np.full(F, -1); last = -1; lt = -1
    for f in range(F):
        if d["poss_pid"][f] >= 0: last = d["poss_pid"][f]; lt = f
        if last >= 0 and f - lt <= 20: pp[f] = last
    restart = np.r_[False, ~np.isnan(s[1:]) & np.isnan(s[:-1])]
    block = np.zeros(F, bool)
    for f in np.where(restart)[0]: block[f:f + 50] = True
    team_of = np.full(F, -1); sign = np.zeros(F)
    i = 0
    while i < F:
        if np.isnan(s[i]) or per[i] not in sign_home: i += 1; continue
        j = i
        while j + 1 < F and s[j + 1] == s[i] and per[j + 1] == per[i]: j += 1
        if j - i >= 60:
            for f in range(i + 30, j + 1):
                if not block[f]:
                    team_of[f] = int(s[i]); sh = sign_home[int(per[f])]
                    sign[f] = sh if s[i] == 0 else -sh
        i = j + 1
    role = d["role"]
    out = dict(X=X, det=d["det"], ball=np.c_[d["ball"], np.zeros(F)].astype(np.float32), period=per, poss_pid=pp,
               frame=np.arange(F), pid=np.arange(len(team)), team=team, role=np.where(role == "GK", "GK", role))
    return out, team_of, sign

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import time
    t0 = time.time()
    with ProcessPoolExecutor(2) as ex:
        for m, _ in zip(match_ids(), ex.map(_parse, match_ids())):
            print(m, f"{time.time()-t0:.0f}s", flush=True)
