import numpy as np, pandas as pd, glob, os
from kloppy import sportec
BL = os.environ.get("IDSSE_DATA", "idsse-data")
CACHE = os.environ.get("DECOY_CACHE", "cache")
IDS = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]

def _parse(mid):
    out = f"{CACHE}/bl_{mid}.npz"
    if os.path.exists(out):
        return dict(np.load(out, allow_pickle=True))
    meta = glob.glob(f"{BL}/*matchinformation*{mid}.xml")[0]
    raw = glob.glob(f"{BL}/*positions*{mid}.xml")[0]
    t = sportec.load_tracking(meta_data=meta, raw_data=raw, sample_rate=0.4, coordinates="sportec")
    df = t.to_df()
    players, team, role = [], [], []
    for ti, tm in enumerate(t.metadata.teams):
        for p in tm.players:
            if f"{p.player_id}_x" in df:
                players.append(p.player_id); team.append(ti)
                role.append("GK" if p.starting_position is not None and p.starting_position.code == "GK" else "X")
    X = np.stack([np.stack([df[f"{p}_x"].values, df[f"{p}_y"].values], -1) for p in players], 1).astype(np.float32)
    home_id = t.metadata.teams[0].team_id
    own = df.ball_owning_team_id.values
    d = dict(X=X, ball=np.c_[df.ball_x.values, df.ball_y.values].astype(np.float32),
             period=df.period_id.values.astype(np.int8), alive=(df.ball_state.values == "alive"),
             own=np.array([0 if o == home_id else (1 if o is not None and o == o else -1) for o in own]),
             team=np.array(team), role=np.array(role))
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(out, **d)
    return d

def load_game(mid):
    d = _parse(mid)
    X, ball, per, alive, own, team, role = d["X"], d["ball"], d["period"], d["alive"], d["own"], d["team"], d["role"].copy()
    F, P = X.shape[:2]
    for t in (0, 1):
        if not any((team == t) & (role == "GK")):
            idx = np.where(team == t)[0]
            with np.errstate(all="ignore"):
                role[idx[np.nanargmax(np.abs(np.nanmean(X[per == 1][:, idx, 0], 0)))]] = "GK"
    sign_home = {}
    for p in (1, 2):
        g = np.where((team == 0) & (role == "GK"))[0][0]
        with np.errstate(all="ignore"):
            sign_home[p] = 1 if np.nanmean(X[per == p, g, 0]) < 0 else -1
    # player in possession: nearest player of the owning team within 1.5 m of the ball
    poss = np.full(F, -1)
    for f in range(F):
        o = own[f]
        if o < 0 or not alive[f] or np.isnan(ball[f, 0]): continue
        idx = np.where(team == o)[0]
        dist = np.linalg.norm(X[f, idx] - ball[f], axis=1)
        if np.nanmin(dist) < 1.5: poss[f] = idx[np.nanargmin(dist)]
    # organised possession: spells of >= 6 s with the ball alive, skipping the first 3 s and 5 s after a restart
    team_of = np.full(F, -1); sign = np.zeros(F)
    restart = np.r_[False, alive[1:] & ~alive[:-1]]
    block = np.zeros(F, bool)
    for f in np.where(restart)[0]: block[f:f + 50] = True
    s = np.where(alive, own, -1)
    i = 0
    while i < F:
        if s[i] < 0: i += 1; continue
        j = i
        while j + 1 < F and s[j + 1] == s[i]: j += 1
        if j - i >= 60:
            for f in range(i + 30, j + 1):
                if not block[f]:
                    team_of[f] = s[i]
                    sh = sign_home.get(int(per[f]), 1)
                    sign[f] = sh if s[i] == 0 else -sh
        i = j + 1
    out = dict(X=X, det=~np.isnan(X[..., 0]), ball=np.c_[ball, np.zeros(F)].astype(np.float32), period=per,
               poss_pid=poss, frame=np.arange(F), pid=np.arange(P), team=team, role=role)
    return out, team_of, sign

if __name__ == "__main__":
    import time
    for m in IDS:
        t0 = time.time(); d, to, sg = load_game(m)
        print(m, d["X"].shape, "organised", round((to >= 0).mean(), 3), "GK", np.where(d["role"] == "GK")[0], f"{time.time()-t0:.0f}s", flush=True)
