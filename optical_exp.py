import numpy as np, pandas as pd, warnings
from matplotlib.path import Path
from detect import detect_core, assign_groups, kinematics, FPS
from value import episode_value
from sens import decide
from load import load_match, match_ids
warnings.filterwarnings("ignore")
rng = np.random.default_rng(7)

# real broadcast camera footprints, relative to the ball
from detect import organised_mask
from load import load_phases
FOOT = []
for m in match_ids():
    d = load_match(m)
    team_of, sgn = organised_mask(d, load_phases(m))
    ok = ~np.isnan(d["cam"][:, 0, 0]) & ~np.isnan(d["ball"][:, 0])
    rel = d["cam"] - d["ball"][:, None, :2]
    # normalise so the attacking team plays towards +x
    s = np.where(sgn == 0, 1, sgn)
    rel = rel * np.stack([s, np.ones_like(s)], -1)[:, None, :]
    bx = d["ball"][:, 0] * s
    FOOT.append((rel, ok, team_of >= 0, bx))
MATCHED = True

def footprint_seq(n, bx0=None, sign=1):
    for _ in range(5000):
        rel, ok, org, bx = FOOT[rng.integers(len(FOOT))]
        s = rng.integers(0, len(ok) - n)
        if not ok[s:s + n].all(): continue
        if MATCHED and bx0 is not None and (not org[s] or abs(bx[s] - bx0) > 10): continue
        return rel[s:s + n] * np.array([sign, 1.0])
    return rel[s:s + n] * np.array([sign, 1.0])

def occlude(Xs, V, ball, slots, line, a0, b, mode):
    n = b - a0 + 1
    bx0 = ball[a0, 0] * SIGN_[0] if not np.isnan(ball[a0, 0]) else None
    poly = footprint_seq(n, bx0, SIGN_[0])
    vis = np.ones((n, len(slots)), bool)
    for k in range(n):
        bp = ball[a0 + k, :2]
        if np.isnan(bp[0]):
            continue
        P = Path(poly[k] + bp)
        vis[k] = P.contains_points(Xs[a0 + k, slots])
    vis[0] = True
    Xh, Vh = Xs.copy(), V.copy()
    last_v = {j: V[a0, j].copy() for j in slots}
    age = {j: 0 for j in slots}
    for k in range(1, n):
        f = a0 + k
        for i, j in enumerate(slots):
            if vis[k, i]:
                last_v[j] = V[f, j].copy(); age[j] = 0
                continue
            age[j] += 1
            if mode == "cv":
                v = last_v[j]
            else:
                others = [o for o in line if o != j]
                vl = np.nanmedian(Vh[f - 1, others], axis=0)
                v = vl + (last_v[j] - vl) * np.exp(-age[j] / FPS / 1.0)
            Vh[f, j] = v
            Xh[f, j] = Xh[f - 1, j] + v / FPS
    return Xh, Vh, vis

SIGN_ = [1]
def run(games, label, tag, reps=5):
    pairs = pd.concat([detect_core(d, t, s, g) for g, (d, t, s) in games.items()], ignore_index=True)
    pairs = assign_groups(pairs)
    e = pairs[pairs.engaged & ~pairs.received]
    print(label + ": runs", pairs.groupby(["match", "runner", "a"]).ngroups, "pairs", len(pairs), "engaged", int(pairs.engaged.sum()), "decoys", int(pairs.decoy.sum()))
    print("observed/expected by line speed:", (e.groupby("sp_g", observed=True).decoy.mean() / 0.05).round(2).to_dict())
    pairs.to_pickle(f"{tag}_pairs.pkl")

    rows = []
    for g, (d, _, _) in games.items():
        Xs, V, S = kinematics(d["X"])
        team = d["team"]
        for idx, ev in e[e.match == g].iterrows():
            a, b, r, j, line = ev.a, ev.b, ev.r_slot, ev.d_slot, list(ev.line)
            truth, _ = decide(Xs, V, S, ev)
            att = [s for s in range(len(team)) if team[s] == team[r]]
            dfn = [s for s in range(len(team)) if team[s] != team[r]]
            v0 = episode_value(Xs, V, d["ball"], att, dfn, r, j, line, a, b, ev.sign)[0] if truth else np.nan
            SIGN_[0] = ev.sign
            slots = [r] + line
            a0 = max(a - 30, 1)
            for mode in ("drift", "cv"):
                for rep in range(reps):
                    Xh, Vh, vis = occlude(Xs, V, d["ball"], slots, line, a0, b, mode)
                    Sh = S.copy(); Sh[a0:b + 1, slots] = np.linalg.norm(Vh[a0:b + 1, slots], axis=2)
                    pred, _ = decide(Xh, Vh, Sh, ev)
                    v1 = episode_value(Xh, Vh, d["ball"], att, dfn, r, j, line, a, b, ev.sign)[0] if truth else np.nan
                    hid = 1 - vis[a - a0:, slots.index(j)].mean()
                    rows.append(dict(idx=idx, match=g, mode=mode, rep=rep, truth=truth, pred=pred, v0=v0, v1=v1, def_hidden=hid))
    R = pd.DataFrame(rows)
    R.to_pickle(f"{tag}_occ.pkl")
    R["band"] = pd.cut(R.def_hidden, [-0.01, 0.0001, 0.25, 0.5, 1.0], labels=["0%", "1-25%", "26-50%", "51-100%"])
    print("\nshare of episodes with defender hidden at all:", (R.def_hidden > 0).mean().round(3), " mean hidden share:", R.def_hidden.mean().round(3))
    def summ(g):
        t = g[g.truth]; tv = t[t.v0 > 1e-6]
        return pd.Series(dict(n_true=len(t), recall=t.pred.mean() if len(t) else np.nan,
                              value_err=np.median(np.abs(tv.v1 - tv.v0) / tv.v0) if len(tv) else np.nan,
                              fp_rate=(g.pred & ~g.truth).sum() / max((~g.truth).sum(), 1)))
    print(R.groupby("mode").apply(summ, include_groups=False).round(3))
    print(R.groupby(["mode", "band"], observed=True).apply(summ, include_groups=False).round(3))

    return pairs, R

if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "metrica"
    if len(sys.argv) > 2 and sys.argv[2] == "random":
        MATCHED = False
    if which == "metrica":
        from metrica import load_game
        run({g: load_game(g) for g in (1, 2, 3)}, "Metrica", "metrica" + ("_matched" if MATCHED else ""))
    elif which == "bundesliga":
        from bundesliga import load_game, IDS
        run({g: load_game(g) for g in IDS}, "Bundesliga", "bundesliga" + ("_matched" if MATCHED else ""))
