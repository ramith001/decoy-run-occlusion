import numpy as np, pandas as pd, warnings, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from detect import kinematics, FPS
from value import episode_value
from sens import decide, extrapolate
from learned import get, feats
warnings.filterwarnings("ignore")
MODELS = pickle.load(open("learned_models.pkl", "rb"))

def test_game(args):
    source, g, sub = args
    d = get(source, g)
    Xs, V, S = kinematics(d["X"]); det, team = d["det"], d["team"]
    bv = np.gradient(d["ball"][:, :2], axis=0) * FPS
    eps = []
    for idx, e in sub.iterrows():
        a, b, r, j, line = e.a, e.b, e.r_slot, e.d_slot, list(e.line)
        if not det[a:b + 1, [r] + line].all(): continue
        for frac in (0.25, 0.5, 0.75):
            h0 = a + max(1, int(round((1 - frac) * (b - a))))
            eps.append(dict(idx=idx, e=e, frac=frac, h0=h0, P=Xs[h0 - 1, e.d_slot].copy(), path=[], vel=[]))
    # batched autoregressive rollout
    step = 0
    while True:
        act = [ep for ep in eps if ep["h0"] + step <= ep["e"].b]
        if not act: break
        F = []
        for ep in act:
            e = ep["e"]; f = ep["h0"] + step; j = e.d_slot
            others = [k for k in e.line if k != j]
            F.append(np.nan_to_num(feats(ep["P"], None, V[ep["h0"] - 1, j], (step + 1) / FPS, Xs[f], V[f], others, e.r_slot, d["ball"][f, :2], bv[f], e.sign)))
        F = np.array(F)
        vx, vy = MODELS[0].predict(F), MODELS[1].predict(F)
        for k, ep in enumerate(act):
            v = np.array([vx[k] * ep["e"].sign, vy[k]])
            ep["P"] = ep["P"] + v / FPS; ep["path"].append(ep["P"].copy()); ep["vel"].append(v)
        step += 1
    learned = {(ep["idx"], ep["frac"]): ep for ep in eps}
    rows = []
    for idx, e in sub.iterrows():
        a, b, r, j, line = e.a, e.b, e.r_slot, e.d_slot, list(e.line)
        if not det[a:b + 1, [r] + line].all(): continue
        o = a - 1
        Xw, Vw, Sw, Bw = Xs[o:b + 1].copy(), V[o:b + 1].copy(), S[o:b + 1].copy(), d["ball"][o:b + 1]
        ew = e.copy(); ew["a"], ew["b"] = 1, b - o
        aw, bw = 1, b - o
        truth, _ = decide(Xw, Vw, Sw, ew); truth = truth and e.engaged
        att = [s for s in range(len(team)) if team[s] == team[r]]
        dfn = [s for s in range(len(team)) if team[s] != team[r]]
        v0 = episode_value(Xw, Vw, Bw, att, dfn, r, j, line, aw, bw, e.sign)[0] if truth else np.nan
        for frac in (0.25, 0.5, 0.75):
            h0 = a + max(1, int(round((1 - frac) * (b - a)))); hw = h0 - o
            for mode in ("drift", "cv", "learned"):
                if mode == "drift": Xh, Vh = extrapolate(Xw, Vw, aw, bw, [j], line, hw)
                elif mode == "cv":
                    Xh, Vh = Xw.copy(), Vw.copy(); n = bw - hw + 1
                    Xh[hw:bw + 1, j] = Xw[hw - 1, j] + np.outer(np.arange(1, n + 1) / FPS, Vw[hw - 1, j]); Vh[hw:bw + 1, j] = Vw[hw - 1, j]
                else:
                    ep = learned[(idx, frac)]; Xh, Vh = Xw.copy(), Vw.copy()
                    Xh[hw:bw + 1, j] = np.array(ep["path"]); Vh[hw:bw + 1, j] = np.array(ep["vel"])
                err = float(np.linalg.norm(Xh[bw, j] - Xw[bw, j]))
                pred = decide(Xh, Vh, Sw, ew)[0] if e.engaged else False
                v1 = episode_value(Xh, Vh, Bw, att, dfn, r, j, line, aw, bw, e.sign)[0] if truth else np.nan
                rows.append(dict(idx=idx, match=g, engaged=e.engaged, mode=mode, hidden=frac, truth=truth, pred=pred, v0=v0, v1=v1, end_err=err))
    return rows

def summary(R, label):
    out = []
    for (m, h), g in R.groupby(["mode", "hidden"]):
        t = g[g.truth]; tv = t[t.v0 > 1e-6]; ne = g[~g.engaged]; eng = g[g.engaged & ~g.truth]
        out.append(dict(mode=m, hidden=h, n_true=len(t), recall=t.pred.mean(), value_err=np.median(np.abs(tv.v1 - tv.v0) / tv.v0),
                        false_pos=int(eng.pred.sum()), n_neg=len(eng), end_err_engaged=g[g.engaged].end_err.median(), end_err_other=ne.end_err.median()))
    print(label); print(pd.DataFrame(out).round(3).to_string(), flush=True)

if __name__ == "__main__":
    from load import match_ids as sc_ids
    from pff import match_ids as pff_ids
    for src, ids, P in (("sc", sorted(sc_ids()), pd.read_pickle("pairs.pkl")), ("pff", sorted(pff_ids()), pd.read_pickle("pff_pairs.pkl"))):
        P = P[~P.received]; te = ids[len(ids) // 2:]
        jobs = []
        for g in te:
            s = P[P.match == g]
            jobs.append((src, g, pd.concat([s[s.engaged], s[~s.engaged].sample(min(150, (~s.engaged).sum()), random_state=1)])))
        with ProcessPoolExecutor(2) as ex:
            R = pd.DataFrame([r for rr in ex.map(test_game, jobs) for r in rr])
        R.to_pickle(f"learned_{src}.pkl")
        summary(R, f"{src}: test matches {len(te)}, pairs {R.idx.nunique()}, true decoys {R[R.truth].idx.nunique()}")
