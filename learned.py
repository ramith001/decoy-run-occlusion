import numpy as np, pandas as pd, warnings, pickle, importlib, sys
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingRegressor
from detect import kinematics, FPS
from value import episode_value
from sens import decide, extrapolate
warnings.filterwarnings("ignore")
NF = 15

def get(source, g):
    if source == "sc":
        from load import load_match
        return load_match(g)
    return importlib.import_module(source).load_game(g)[0]

def feats(P, Vj_prev, v_last, age, Xf, Vf, others, r, ball_f, ball_v, sg):
    """features for one frame; P = defender position at previous frame"""
    vline = np.nanmedian(Vf[others], 0)
    cline = np.nanmedian(Xf[others], 0)
    rel_line = P - cline
    rel_r = Xf[r] - P
    vr = Vf[r]
    if np.isnan(ball_f[0]):
        rel_b, bv, bf = np.zeros(2), np.zeros(2), 0.0
    else:
        rel_b, bv, bf = ball_f - P, np.nan_to_num(ball_v), 1.0
    s = np.array([sg, 1.0])
    return np.r_[age, v_last * s, vline * s, rel_line * s, rel_r * s, vr * s, rel_b * s, bf][:NF] if False else np.r_[age, v_last * s, vline * s, rel_line * s, rel_r * s, vr * s, rel_b * s]

def training_rows(args):
    source, g, sub = args
    d = get(source, g)
    Xs, V, S = kinematics(d["X"]); det = d["det"]
    bv = np.gradient(d["ball"][:, :2], axis=0) * FPS
    Xr, Yr = [], []
    for _, e in sub.iterrows():
        a, b, r, j, line = e.a, e.b, e.r_slot, e.d_slot, list(e.line)
        if not det[a:b + 1, [r] + line].all(): continue
        others = [k for k in line if k != j]; sg = e.sign
        for frac in (0.25, 0.5, 0.75):
            h0 = a + max(1, int(round((1 - frac) * (b - a))))
            v_last = V[h0 - 1, j]
            for f in range(h0, b + 1):
                x = feats(Xs[f - 1, j], None, v_last, (f - h0 + 1) / FPS, Xs[f], V[f], others, r, d["ball"][f, :2], bv[f], sg)
                if np.isnan(x).any(): continue
                Xr.append(x); Yr.append(V[f, j] * np.array([sg, 1.0]))
    return np.array(Xr), np.array(Yr)

def rollout(models, Xs, V, ball, bv, a, b, j, line, r, h0, sg):
    Xh, Vh = Xs.copy(), V.copy()
    others = [k for k in line if k != j]
    v_last = V[h0 - 1, j]; s = np.array([sg, 1.0])
    for f in range(h0, b + 1):
        x = feats(Xh[f - 1, j], None, v_last, (f - h0 + 1) / FPS, Xh[f], Vh[f], others, r, ball[f, :2], bv[f], sg)
        x = np.nan_to_num(x)[None]
        v = np.array([models[0].predict(x)[0], models[1].predict(x)[0]]) * s
        Vh[f, j] = v; Xh[f, j] = Xh[f - 1, j] + v / FPS
    return Xh, Vh

def test_game(args):
    source, g, sub, models = args
    d = get(source, g)
    Xs, V, S = kinematics(d["X"]); det, team = d["det"], d["team"]
    bv = np.gradient(d["ball"][:, :2], axis=0) * FPS
    rows = []
    for idx, e in sub.iterrows():
        a, b, r, j, line = e.a, e.b, e.r_slot, e.d_slot, list(e.line)
        if not det[a:b + 1, [r] + line].all(): continue
        truth, _ = decide(Xs, V, S, e)
        att = [s for s in range(len(team)) if team[s] == team[r]]
        dfn = [s for s in range(len(team)) if team[s] != team[r]]
        v0 = episode_value(Xs, V, d["ball"], att, dfn, r, j, line, a, b, e.sign)[0] if truth and e.engaged else np.nan
        for frac in (0.25, 0.5, 0.75):
            h0 = a + max(1, int(round((1 - frac) * (b - a))))
            for mode in ("drift", "cv", "learned"):
                if mode == "drift": Xh, Vh = extrapolate(Xs, V, a, b, [j], line, h0)
                elif mode == "cv":
                    Xh, Vh = Xs.copy(), V.copy(); n = b - h0 + 1
                    Xh[h0:b + 1, j] = Xs[h0 - 1, j] + np.outer(np.arange(1, n + 1) / FPS, V[h0 - 1, j]); Vh[h0:b + 1, j] = V[h0 - 1, j]
                else: Xh, Vh = rollout(models, Xs, V, d["ball"], bv, a, b, j, line, r, h0, e.sign)
                err = float(np.linalg.norm(Xh[b, j] - Xs[b, j]))
                if e.engaged:
                    pred, _ = decide(Xh, Vh, S, e)
                    v1 = episode_value(Xh, Vh, d["ball"], att, dfn, r, j, line, a, b, e.sign)[0] if truth else np.nan
                else:
                    pred, v1 = False, np.nan
                rows.append(dict(idx=idx, match=g, engaged=e.engaged, mode=mode, hidden=frac, truth=truth and e.engaged, pred=pred, v0=v0, v1=v1, end_err=err))
    return rows

if __name__ == "__main__":
    from load import match_ids as sc_ids
    from pff import match_ids as pff_ids
    sets = {"sc": (sorted(sc_ids()), pd.read_pickle("pairs.pkl")), "pff": (sorted(pff_ids()), pd.read_pickle("pff_pairs.pkl"))}
    jobs_tr, jobs_te = [], {}
    rng = np.random.default_rng(0)
    for src, (ids, P) in sets.items():
        P = P[~P.received]
        tr, te = ids[: len(ids) // 2], ids[len(ids) // 2:]
        for g in tr:
            s = P[P.match == g]
            s = pd.concat([s[s.engaged], s[~s.engaged].sample(min(400, (~s.engaged).sum()), random_state=0)])
            jobs_tr.append((src, g, s))
        jobs_te[src] = [(src, g, None) for g in te]
    with ProcessPoolExecutor(2) as ex:
        parts = list(ex.map(training_rows, jobs_tr))
    Xtr = np.vstack([p[0] for p in parts if len(p[0])]); Ytr = np.vstack([p[1] for p in parts if len(p[0])])
    print("training rows", len(Xtr), flush=True)
    models = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0).fit(Xtr, Ytr[:, k]) for k in (0, 1)]
    pickle.dump(models, open("learned_models.pkl", "wb"))
    print("saved learned_models.pkl; run learned_test.py to evaluate")
