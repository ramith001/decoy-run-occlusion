import numpy as np, pandas as pd
from detect import kinematics, FPS
from value import episode_value
from load import load_match
from sens import decide

def extrap_cv(Xs, V, a, b, slots, h0):
    Xh, Vh = Xs.copy(), V.copy()
    for j in slots:
        v0 = V[h0 - 1, j]
        n = b - h0 + 1
        Xh[h0:b + 1, j] = Xs[h0 - 1, j] + np.outer(np.arange(1, n + 1) / FPS, v0)
        Vh[h0:b + 1, j] = v0
    return Xh, Vh

df = pd.read_pickle("pairs_valued.pkl")
pool = df[df.engaged & ~df.received]
rows, nat = [], []
for mid, g in pool.groupby("match"):
    d = load_match(mid)
    Xs, V, S = kinematics(d["X"])
    det, team = d["det"], d["team"]
    for idx, e in g.iterrows():
        a, b, line = e.a, e.b, list(e.line)
        nat.append(dict(idx=idx, match=mid, def_det=det[a:b + 1, e.d_slot].mean(), decoy=e.decoy))
        if not det[a:b + 1, [e.r_slot] + line].all():
            continue
        truth, _ = decide(Xs, V, S, e)
        t_att = team[e.r_slot]
        att = [s for s in range(len(team)) if team[s] == t_att]
        dfn = [s for s in range(len(team)) if team[s] != t_att]
        v0 = episode_value(Xs, V, d["ball"], att, dfn, e.r_slot, e.d_slot, line, a, b, e.sign)[0] if truth else np.nan
        for frac in (0.25, 0.5, 0.75):
            h0 = a + max(1, int(round((1 - frac) * (b - a))))
            Xh, Vh = extrap_cv(Xs, V, a, b, [e.d_slot], h0)
            pred, _ = decide(Xh, Vh, S, e)
            v1 = episode_value(Xh, Vh, d["ball"], att, dfn, e.r_slot, e.d_slot, line, a, b, e.sign)[0] if truth else np.nan
            rows.append(dict(idx=idx, match=mid, who="defender_cv", hidden=frac, truth=truth, pred=pred, v0=v0, v1=v1))
R = pd.concat([pd.read_pickle("sens.pkl").merge(df[["match"]], left_on="idx", right_index=True), pd.DataFrame(rows)], ignore_index=True)
R.to_pickle("sens_all.pkl")

def stats(g):
    t = g[g.truth]
    rec = t.pred.mean() if len(t) else np.nan
    tv = t[t.v0 > 1e-6]
    verr = np.median(np.abs(tv.v1 - tv.v0) / tv.v0) if len(tv) else np.nan
    fp = (g.pred & ~g.truth).sum()
    return rec, verr, fp

rng = np.random.default_rng(0)
out = []
for (who, h), g in R.groupby(["who", "hidden"]):
    rec, verr, fp = stats(g)
    ms = g.match.unique()
    br, bv = [], []
    for _ in range(1000):
        s = rng.choice(ms, len(ms))
        gb = pd.concat([g[g.match == m] for m in s])
        r_, v_, _ = stats(gb)
        br.append(r_); bv.append(v_)
    out.append(dict(who=who, hidden=h, n_true=int(g.truth.sum()), recall=rec, rec_lo=np.nanpercentile(br, 2.5), rec_hi=np.nanpercentile(br, 97.5),
                    value_err=verr, v_lo=np.nanpercentile(bv, 2.5), v_hi=np.nanpercentile(bv, 97.5), false_pos=int(fp)))
T = pd.DataFrame(out)
print(T.round(3).to_string())
N = pd.DataFrame(nat)
N["vis"] = pd.cut(N.def_det, [-0.01, 0.5, 0.999, 1.0], labels=["mostly hidden", "partly hidden", "fully visible"])
print(N.groupby("vis", observed=True).agg(n=("decoy", "size"), decoy_rate=("decoy", "mean")).round(3))
print("totals: matches", df.match.nunique(), "runs", df.groupby(["match", "runner", "a"]).ngroups, "pairs", len(df), "engaged", int(df.engaged.sum()), "decoys", int(df.decoy.sum()))
