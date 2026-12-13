import numpy as np, pandas as pd, json, os
from kloppy import metrica as km
MR = os.environ.get("METRICA_DATA", "sample-data/data")
L, W = 105.0, 68.0

def _csv_tracking(g):
    out = {}
    for side in ("Home", "Away"):
        f = f"{MR}/Sample_Game_{g}/Sample_Game_{g}_RawTrackingData_{side}_Team.csv"
        hdr = pd.read_csv(f, skiprows=2, nrows=0).columns
        cols = []
        for i, c in enumerate(hdr):
            cols.append(c if not c.startswith("Unnamed") else hdr[i - 1] + "_y")
        df = pd.read_csv(f, skiprows=3, header=None, names=cols)
        out[side] = df
    h, a = out["Home"], out["Away"]
    players = [(c, 0) for c in h.columns if c.startswith("Player") and not c.endswith("_y")]
    players += [(c, 1) for c in a.columns if c.startswith("Player") and not c.endswith("_y")]
    F = len(h)
    X = np.full((F, len(players), 2), np.nan)
    for k, (c, t) in enumerate(players):
        src = h if t == 0 else a
        X[:, k, 0], X[:, k, 1] = src[c].values, src[c + "_y"].values
    ball = np.c_[h["Ball"].values, h["Ball_y"].values]
    return X, ball, h["Period"].values, [p for p, _ in players], np.array([t for _, t in players])

def _csv_events(g, names):
    e = pd.read_csv(f"{MR}/Sample_Game_{g}/Sample_Game_{g}_RawEventsData.csv")
    e = e.rename(columns={"Start Frame": "sf", "End Frame": "ef", "From": "fr", "To": "to"})
    e["team"] = (e.Team == "Away").astype(int)
    e["type"] = e.Type
    return e[["team", "type", "sf", "ef", "fr", "to"]]

def _epts(g):
    d = f"{MR}/Sample_Game_{g}"
    t = km.load_tracking_epts(f"{d}/Sample_Game_{g}_metadata.xml", f"{d}/Sample_Game_{g}_tracking.txt")
    df = t.to_df()
    teams = t.metadata.teams
    players, tm = [], []
    for ti, team in enumerate(teams):
        for p in team.players:
            if f"{p.player_id}_x" in df:
                players.append(p.player_id); tm.append(ti)
    F = len(df)
    X = np.full((F, len(players), 2), np.nan)
    for k, p in enumerate(players):
        X[:, k, 0], X[:, k, 1] = df[f"{p}_x"].values, df[f"{p}_y"].values
    ball = np.c_[df.ball_x.values, df.ball_y.values]
    ev = json.load(open(f"{d}/Sample_Game_{g}_events.json"))["data"]
    home_id = teams[0].team_id
    rows = [dict(team=0 if r["team"]["id"] == home_id else 1, type=r["type"]["name"],
                 sf=r["start"]["frame"], ef=r["end"]["frame"],
                 fr=(r.get("from") or {}).get("id"), to=(r.get("to") or {}).get("id")) for r in ev]
    f0 = df.frame_id.values[0]
    e = pd.DataFrame(rows)
    e["sf"] -= f0; e["ef"] -= f0
    return X, ball, df.period_id.values, players, np.array(tm), e

def load_game(g):
    if g in (1, 2):
        X, ball, period, players, team = _csv_tracking(g)
        ev = _csv_events(g, players)
        ev["sf"] -= 1; ev["ef"] -= 1
    else:
        X, ball, period, players, team, ev = _epts(g)
    # to metres, centre origin, y up
    X = np.stack([X[..., 0] * L - L / 2, (0.5 - X[..., 1]) * W], -1)
    ball = np.stack([ball[:, 0] * L - L / 2, (0.5 - ball[:, 1]) * W], -1)
    F25 = len(period)
    # resample 25 Hz -> 10 Hz
    t10 = np.arange(0, F25 - 1, 2.5)
    i0 = np.floor(t10).astype(int); w = (t10 - i0)[:, None, None]
    X10 = X[i0] * (1 - w) + X[i0 + 1] * w
    b10 = ball[i0] * (1 - w[:, :, 0]) + ball[i0 + 1] * w[:, :, 0]
    per10 = period[i0]
    to10 = lambda f: np.clip(np.round(np.asarray(f, float) / 2.5).astype(int), 0, len(t10) - 1)
    pid = np.arange(len(players))
    pmap = {p: i for i, p in enumerate(players)}
    # goalkeepers: player per team closest to own goal on average in period 1
    role = np.array(["X"] * len(players), dtype=object)
    sign_home = {}
    for p in (1, 2):
        m = per10 == p
        for t in (0, 1):
            idx = [k for k in range(len(players)) if team[k] == t]
            with np.errstate(all="ignore"): mx = np.nanmean(X10[m][:, idx, 0], axis=0)
            if p == 1:
                gk = idx[int(np.nanargmax(np.abs(mx)))]
                role[gk] = "GK"
        gk_home = [k for k in range(len(players)) if team[k] == 0 and role[k] == "GK"][0]
        sign_home[p] = 1 if np.nanmean(X10[m, gk_home, 0]) < 0 else -1
    # possession and organised phases from events
    F = len(t10)
    poss_team = np.full(F, -1); poss_pid = np.full(F, -1)
    ev = ev.sort_values("sf").reset_index(drop=True)
    on_ball = ev[ev.type.isin(["PASS", "RECOVERY", "SHOT", "SET PIECE", "BALL LOST"])]
    for _, r in on_ball.iterrows():
        a, b = to10(r.sf), to10(max(r.ef, r.sf))
        poss_team[a:b + 1] = r.team
        if r.fr in pmap: poss_pid[a:b + 1] = pmap[r.fr]
        if r.type == "PASS" and r.to in pmap: poss_pid[b] = pmap[r.to]
    s = pd.Series(np.where(poss_team >= 0, poss_team, np.nan)).ffill().to_numpy(copy=True)
    s2 = pd.Series(np.where(poss_pid >= 0, poss_pid, np.nan)).ffill().to_numpy(copy=True)
    dead = ev[ev.type.isin(["BALL OUT", "FAULT RECEIVED"])]
    for _, r in dead.iterrows():
        a = to10(r.sf); nxt = ev[(ev.sf > r.sf) & ev.type.isin(["SET PIECE", "PASS"])].sf
        b = to10(nxt.iloc[0]) if len(nxt) else a
        s[a:b + 1] = np.nan
    team_of = np.full(F, -1); sign = np.zeros(F)
    # organised: possession spells of >= 6 s, skipping the first 3 s (transition) and 5 s after set pieces
    sp_frames = set()
    for _, r in ev[ev.type == "SET PIECE"].iterrows():
        a = to10(r.sf); sp_frames.update(range(a, a + 50))
    i = 0
    while i < F:
        if np.isnan(s[i]): i += 1; continue
        j = i
        while j + 1 < F and s[j + 1] == s[i]: j += 1
        if (j - i) >= 60:
            for f in range(i + 30, j + 1):
                if f not in sp_frames:
                    team_of[f] = int(s[i])
                    sh = sign_home.get(int(per10[f]), 1)
                    sign[f] = sh if s[i] == 0 else -sh
        i = j + 1
    pp = np.where(np.isnan(s2), -1, s2).astype(int)
    d = dict(X=X10.astype(np.float32), det=~np.isnan(X10[..., 0]), ball=np.c_[b10, np.zeros(F)].astype(np.float32),
             period=per10, poss_pid=pp, frame=np.arange(F), pid=pid, team=team, role=role.astype(str))
    return d, team_of, sign

if __name__ == "__main__":
    for g in (1, 2, 3):
        d, team_of, sign = load_game(g)
        print(g, d["X"].shape, "organised share", round((team_of >= 0).mean(), 3), "GKs", np.where(d["role"] == "GK")[0], "visible", round(np.mean(~np.isnan(d["X"][..., 0])), 3))
