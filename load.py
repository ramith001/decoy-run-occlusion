import orjson, json, numpy as np, pandas as pd, os
ROOT = os.environ.get("SKILLCORNER_MATCHES", "opendata/data/matches")
CACHE = os.environ.get("DECOY_CACHE", "cache")
os.makedirs(CACHE, exist_ok=True)

def match_ids():
    return sorted(os.listdir(ROOT))

def load_match(mid):
    mid = str(mid)
    out = f"{CACHE}/{mid}.npz"
    meta = json.load(open(f"{ROOT}/{mid}/{mid}_match.json"))
    if os.path.exists(out):
        d = dict(np.load(out, allow_pickle=True))
        d["meta"] = meta
        return d
    players = meta["players"]
    pid = [p["id"] for p in players]
    slot = {p: i for i, p in enumerate(pid)}
    home = meta["home_team"]["id"]
    team = np.array([0 if p["team_id"] == home else 1 for p in players])
    role = np.array([p["player_role"]["acronym"] for p in players])
    lines = open(f"{ROOT}/{mid}/{mid}_tracking_extrapolated.jsonl", "rb").read().splitlines()
    F, P = len(lines), len(pid)
    X = np.full((F, P, 2), np.nan, np.float32)
    det = np.zeros((F, P), bool)
    ball = np.full((F, 3), np.nan, np.float32)
    period = np.zeros(F, np.int8)
    poss_pid = np.full(F, -1, np.int64)
    cam = np.full((F, 4, 2), np.nan, np.float32)
    frame = np.zeros(F, np.int64)
    for i, ln in enumerate(lines):
        r = orjson.loads(ln)
        frame[i] = r["frame"]
        period[i] = r["period"] or 0
        b = r["ball_data"]
        if b["x"] is not None:
            ball[i] = (b["x"], b["y"], b["z"] or 0)
        if r["possession"]["player_id"] is not None:
            poss_pid[i] = r["possession"]["player_id"]
        c = r["image_corners_projection"]
        if c["x_top_left"] is not None:
            cam[i] = [(c["x_top_left"], c["y_top_left"]), (c["x_top_right"], c["y_top_right"]),
                      (c["x_bottom_right"], c["y_bottom_right"]), (c["x_bottom_left"], c["y_bottom_left"])]
        for p in r["player_data"]:
            j = slot.get(p["player_id"])
            if j is None:
                continue
            X[i, j] = (p["x"], p["y"])
            det[i, j] = bool(p["is_detected"])
    d = dict(X=X, det=det, ball=ball, period=period, poss_pid=poss_pid, cam=cam, frame=frame,
             pid=np.array(pid), team=team, role=role)
    np.savez_compressed(out, **d)
    d["meta"] = meta
    return d

def load_phases(mid):
    return pd.read_csv(f"{ROOT}/{mid}/{mid}_phases_of_play.csv")

if __name__ == "__main__":
    import sys, time
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        for mid, _ in zip(match_ids(), ex.map(load_match, match_ids())):
            print("done", mid, flush=True)
