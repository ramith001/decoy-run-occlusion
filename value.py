import numpy as np, pandas as pd
from detect import kinematics, FPS
from load import load_match

TAU = 2.75
REACT, VMAX, SIG = 0.7, 5.0, 0.45
gx, gy = np.meshgrid(np.arange(-51.5, 52.5, 2.0), np.arange(-33, 34, 2.0))
CELLS = np.c_[gx.ravel(), gy.ravel()]

import os
_XT = None
def threat(sign):
    global _XT
    gxn = CELLS[:, 0] * sign
    if os.environ.get("THREAT") == "xt":
        if _XT is None:
            _XT = np.load(os.environ.get("XT_GRID", os.path.join(os.path.dirname(os.path.abspath(__file__)), "xt_grid.npy")))
        nx, ny = _XT.shape
        i = np.clip(((gxn + 52.5) / 105 * nx).astype(int), 0, nx - 1)
        j = np.clip(((34 - CELLS[:, 1]) / 68 * ny).astype(int), 0, ny - 1)
        return _XT[i, j]
    dist = np.hypot(52.5 - gxn, CELLS[:, 1])
    a1 = np.arctan2(3.66 - CELLS[:, 1], 52.5 - gxn)
    a2 = np.arctan2(-3.66 - CELLS[:, 1], 52.5 - gxn)
    ang = np.abs(a1 - a2) / np.pi
    return (0.3 + 0.7 * ang) / (1 + np.exp(0.18 * (dist - 14)))

def arrival(P, V):
    p = P + V * REACT
    return REACT + np.linalg.norm(CELLS[None] - p[:, None], axis=2) / VMAX

def control(Ta, Td):
    ta, td = Ta.min(0), Td.min(0)
    return 1 / (1 + np.exp(-np.pi / np.sqrt(3) / SIG * (ta - td)))

def counterfactual(Xs, V, a, b, j, line):
    others = [k for k in line if k != j]
    vline = np.nanmedian(V[a:b + 1, others], axis=1)
    r0 = V[a, j] - vline[0]
    t = np.arange(b - a + 1) / FPS
    vel = vline + r0[None] * np.exp(-t / TAU)[:, None]
    P = Xs[a, j] + np.r_[np.zeros((1, 2)), np.cumsum(vel[:-1], 0) / FPS]
    return P, vel

def episode_value(Xs, V, ball, att, dfn, r, j, line, a, b, sign):
    P_cf, V_cf = counterfactual(Xs, V, a, b, j, line)
    w_thr = threat(sign)
    tot, split = 0.0, np.zeros(3)
    for k, f in enumerate(range(a, b + 1)):
        ok_a = [s for s in att if not np.isnan(Xs[f, s, 0])]
        ok_d = [s for s in dfn if not np.isnan(Xs[f, s, 0])]
        Ta = arrival(Xs[f, ok_a], V[f, ok_a])
        Td = arrival(Xs[f, ok_d], V[f, ok_d])
        jd = ok_d.index(j)
        Td_cf = Td.copy()
        Td_cf[jd] = arrival(P_cf[k][None], V_cf[k][None])[0]
        c_obs, c_cf = control(Ta, Td), control(Ta, Td_cf)
        hole = (c_cf > 0.5) & (c_obs < c_cf - 0.1)
        if not hole.any():
            continue
        bpos = ball[f, :2] if not np.isnan(ball[f, 0]) else Xs[f, r]
        w_ball = np.exp(-np.sum((CELLS - bpos) ** 2, 1) / (2 * 20.0 ** 2))
        val = (w_thr * w_ball * (c_cf - c_obs))[hole] / FPS
        tot += val.sum()
        first_a = np.array(ok_a)[Ta[:, hole].argmin(0)]
        def_first = Td[:, hole].min(0) < Ta[:, hole].min(0)
        split += [val[def_first].sum(), val[~def_first & (first_a == r)].sum(), val[~def_first & (first_a != r)].sum()]
    return tot, split

def run_all(df):
    rows = []
    for mid, g in df[df.decoy].groupby("match"):
        d = load_match(mid)
        Xs, V, S = kinematics(d["X"])
        team = d["team"]
        for _, e in g.iterrows():
            t_att = team[e.r_slot]
            att = [s for s in range(len(team)) if team[s] == t_att]
            dfn = [s for s in range(len(team)) if team[s] != t_att]
            v, sp = episode_value(Xs, V, d["ball"], att, dfn, e.r_slot, e.d_slot, list(e.line), e.a, e.b, e.sign)
            rows.append(dict(idx=e.name, hole_value=v, def_share=sp[0], runner_share=sp[1], mate_share=sp[2]))
    return pd.DataFrame(rows).set_index("idx")

def cf_validation(df, n_per_match=150, seed=0):
    rng = np.random.default_rng(seed)
    err_m, err_b = [], []
    for mid, g in df[~df.engaged].groupby("match"):
        d = load_match(mid)
        Xs, V, S = kinematics(d["X"])
        for _, e in g.sample(min(n_per_match, len(g)), random_state=seed).iterrows():
            a, b, j, line = e.a, e.b, e.d_slot, list(e.line)
            if np.isnan(Xs[a:b + 1, line]).any():
                continue
            P, _ = counterfactual(Xs, V, a, b, j, line)
            others = [k for k in line if k != j]
            vline = np.nanmedian(V[a:b + 1, others], axis=1)
            Pb = Xs[a, j] + np.r_[np.zeros((1, 2)), np.cumsum(vline[:-1], 0) / FPS]
            err_m.append(np.linalg.norm(P[-1] - Xs[b, j]))
            err_b.append(np.linalg.norm(Pb[-1] - Xs[b, j]))
    return np.array(err_m), np.array(err_b)

if __name__ == "__main__":
    df = pd.read_pickle("pairs.pkl")
    em, eb = cf_validation(df)
    red = 1 - em.mean() / eb.mean()
    rng = np.random.default_rng(1)
    boots = [1 - em[i].mean() / eb[i].mean() for i in (rng.integers(0, len(em), len(em)) for _ in range(1000))]
    print(f"counterfactual endpoint error: model {em.mean():.2f} m vs line-only {eb.mean():.2f} m, reduction {red:.1%} (95% CI {np.percentile(boots,2.5):.1%} to {np.percentile(boots,97.5):.1%}), n={len(em)}")
    vals = run_all(df)
    df = df.join(vals)
    df.to_pickle("pairs_valued.pkl")
    dec = df[df.decoy]
    tot = dec[["def_share", "runner_share", "mate_share"]].sum()
    print("decoys valued:", len(dec), " with a hole:", (dec.hole_value > 0).sum())
    print("hole value control split:", (tot / tot.sum()).round(3).to_dict())
    print(dec.hole_value.describe().round(4))
