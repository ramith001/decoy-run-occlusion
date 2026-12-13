import numpy as np, pandas as pd
from detect import kinematics, FPS, ENG_DIST, ENG_ANG, ENG_DUR, START_DIST, RUN_OFF
from value import episode_value
from load import load_match

def extrapolate(Xs, V, a, b, slots, line, h0):
    Xh, Vh = Xs.copy(), V.copy()
    for j in slots:
        others = [k for k in line if k not in slots] or [k for k in line if k != j]
        vline = np.nanmedian(V[h0:b + 1, others], axis=1)
        v0 = V[h0 - 1, j]
        t = np.arange(1, b - h0 + 2) / FPS
        vel = vline + (v0 - vline[0])[None] * np.exp(-t / 1.0)[:, None]
        Xh[h0:b + 1, j] = Xs[h0 - 1, j] + np.cumsum(vel, 0) / FPS
        Vh[h0:b + 1, j] = vel
    return Xh, Vh

def decide(Xs, V, S, e):
    a, b, r, j, line = e.a, e.b, e.r_slot, e.d_slot, list(e.line)
    disp = {k: Xs[b, k] - Xs[a, k] for k in line}
    ref = np.nanmedian([disp[k] for k in line if k != j], axis=0)
    dev = float(np.linalg.norm(disp[j] - ref))
    dd = np.linalg.norm(Xs[a:b + 1, j] - Xs[a:b + 1, r], axis=1)
    vr, vj = V[a:b + 1, r], V[a:b + 1, j]
    cos = np.sum(vr * vj, 1) / (np.linalg.norm(vr, axis=1) * np.linalg.norm(vj, axis=1) + 1e-9)
    sj = np.linalg.norm(vj, axis=1)
    eng = (dd < ENG_DIST) & (cos > np.cos(np.radians(ENG_ANG))) & (sj >= RUN_OFF) & (S[a:b + 1, r] >= RUN_OFF)
    best = cur = 0
    for x in eng:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    engaged = np.linalg.norm(Xs[a, j] - Xs[a, r]) < START_DIST and best / FPS >= ENG_DUR
    return bool(engaged and dev > e.thr), dev

if __name__ == "__main__":
    df = pd.read_pickle("pairs_valued.pkl")
    # natural check: how much of each decoy episode was actually seen
    dec = df[df.decoy]
    print("decoy episodes, share of runner+defender frames on camera:")
    print(dec.det_frac.describe().round(2))
    print("fully on camera:", (dec.det_frac == 1).mean().round(3))
    # simulated occlusion on fully observed candidates
    rows = []
    pool = df[df.engaged & ~df.received]
    for mid, g in pool.groupby("match"):
        d = load_match(mid)
        Xs, V, S = kinematics(d["X"])
        det, team = d["det"], d["team"]
        for idx, e in g.iterrows():
            a, b, line = e.a, e.b, list(e.line)
            if not det[a:b + 1, [e.r_slot] + line].all():
                continue
            truth, dev0 = decide(Xs, V, S, e)
            t_att = team[e.r_slot]
            att = [s for s in range(len(team)) if team[s] == t_att]
            dfn = [s for s in range(len(team)) if team[s] != t_att]
            v0 = episode_value(Xs, V, d["ball"], att, dfn, e.r_slot, e.d_slot, line, a, b, e.sign)[0] if truth else np.nan
            for who in ("defender", "whole_line"):
                slots = [e.d_slot] if who == "defender" else line
                for frac in (0.25, 0.5, 0.75):
                    h0 = a + max(1, int(round((1 - frac) * (b - a))))
                    Xh, Vh = extrapolate(Xs, V, a, b, slots, line, h0)
                    pred, dev1 = decide(Xh, Vh, S, e)
                    v1 = episode_value(Xh, Vh, d["ball"], att, dfn, e.r_slot, e.d_slot, line, a, b, e.sign)[0] if truth else np.nan
                    rows.append(dict(idx=idx, who=who, hidden=frac, truth=truth, pred=pred, dev0=dev0, dev1=dev1, v0=v0, v1=v1))
    R = pd.DataFrame(rows)
    R.to_pickle("sens.pkl")
    n_ep = R.idx.nunique()
    print(f"\nfully observed engaged runs: {n_ep}, true decoys among them: {R.drop_duplicates('idx').truth.sum()}")
    def summ(g):
        tp = (g.truth & g.pred).sum()
        rec = tp / max(g.truth.sum(), 1)
        prec = tp / max(g.pred.sum(), 1)
        t = g[g.truth & (g.v0 > 1e-6)]
        verr = np.median(np.abs(t.v1 - t.v0) / t.v0) if len(t) else np.nan
        return pd.Series(dict(recall=rec, precision=prec, agree=(g.truth == g.pred).mean(),
                              dev_err_m=np.median(np.abs(g.dev1 - g.dev0)), value_err=verr))
    print(R.groupby(["who", "hidden"]).apply(summ, include_groups=False).round(3))
