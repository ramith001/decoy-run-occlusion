"""Reactive back-line model: one shared model predicts each line defender's velocity from his own state,
his line-mates, the nearest attackers and the ball. Rolled out jointly for all four defenders."""
import numpy as np, pandas as pd, warnings, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingRegressor
from detect import kinematics, FPS
from value import arrival, control, threat, CELLS, counterfactual
from learned import get
warnings.filterwarnings("ignore")

def feat(i, PL, VL, att_X, att_V, ball, bvel, sg):
    s = np.array([sg, 1.0])
    others = [k for k in range(len(PL)) if k != i]
    c = PL[others].mean(0); vo = np.median(VL[others], 0)
    p, v = PL[i], VL[i]
    dd = np.linalg.norm(att_X - p, axis=1); o = np.argsort(dd)
    n1, n2 = o[0], o[1]
    if np.isnan(ball[0]): rb, bv, bf = np.zeros(2), np.zeros(2), 0.0
    else: rb, bv, bf = ball - p, np.nan_to_num(bvel), 1.0
    return np.r_[v * s, (p - c) * s, vo * s, p[0] * sg, p[1], rb * s, bv * s, bf,
                 (att_X[n1] - p) * s, att_V[n1] * s, (att_X[n2] - p) * s, att_V[n2] * s]

def rows_game(args):
    source, g, sub = args
    d = get(source, g); Xs, V, S = kinematics(d["X"]); det, team = d["det"], d["team"]
    bvel = np.gradient(d["ball"][:, :2], axis=0) * FPS
    Xr, Yr = [], []
    for _, e in sub.iterrows():
        a, b, r, line = e.a, e.b, e.r_slot, list(e.line)
        if not det[a:b + 1, [r] + line].all(): continue
        att = [k for k in range(len(team)) if team[k] == team[r] and not np.isnan(Xs[a, k, 0])]
        for f in range(a + 1, b + 1):
            PL, VL = Xs[f - 1, line], V[f - 1, line]
            if np.isnan(PL).any() or np.isnan(Xs[f - 1, att]).any(): continue
            for i in range(4):
                x = feat(i, PL, VL, Xs[f - 1, att], V[f - 1, att], d["ball"][f - 1, :2], bvel[f - 1], e.sign)
                Xr.append(x); Yr.append(V[f, line[i]] * np.array([e.sign, 1.0]))
    return np.array(Xr), np.array(Yr)

def rollout(models, Xs, V, ball, bvel, att, a, b, line, sg, att_X=None, att_V=None, fixed=None):
    """roll the four line defenders forward from frame a; fixed = dict slot->True keeps that defender on its true path"""
    n = b - a + 1
    PL = np.zeros((n, 4, 2)); VL = np.zeros((n, 4, 2))
    PL[0], VL[0] = Xs[a, line], V[a, line]
    AX = Xs[a:b + 1, att] if att_X is None else att_X
    AV = V[a:b + 1, att] if att_V is None else att_V
    s = np.array([sg, 1.0])
    for k in range(1, n):
        F = np.array([feat(i, PL[k - 1], VL[k - 1], AX[k - 1], AV[k - 1], ball[a + k - 1, :2], bvel[a + k - 1], sg) for i in range(4)])
        F = np.nan_to_num(F)
        v = np.stack([models[0].predict(F), models[1].predict(F)], 1) * s
        for i in range(4):
            if fixed and fixed.get(i):
                PL[k, i], VL[k, i] = Xs[a + k, line[i]], V[a + k, line[i]]
            else:
                VL[k, i] = v[i]; PL[k, i] = PL[k - 1, i] + v[i] / FPS
    return PL, VL

def hole_value(Xs, V, ball, att_all, dfn, line, a, b, sg, P_cf, V_cf, r):
    w_thr = threat(sg); tot = 0.0; split = np.zeros(3)
    for k, f in enumerate(range(a, b + 1)):
        ok_a = [s for s in att_all if not np.isnan(Xs[f, s, 0])]
        ok_d = [s for s in dfn if not np.isnan(Xs[f, s, 0])]
        Ta = arrival(Xs[f, ok_a], V[f, ok_a]); Td = arrival(Xs[f, ok_d], V[f, ok_d]); Tc = Td.copy()
        for i, sl in enumerate(line):
            if sl in ok_d and P_cf[i] is not None:
                Tc[ok_d.index(sl)] = arrival(P_cf[i][k][None], V_cf[i][k][None])[0]
        c_obs, c_cf = control(Ta, Td), control(Ta, Tc)
        hole = (c_cf > 0.5) & (c_obs < c_cf - 0.1)
        if not hole.any(): continue
        bp = ball[f, :2] if not np.isnan(ball[f, 0]) else Xs[f, r]
        wb = np.exp(-np.sum((CELLS - bp) ** 2, 1) / (2 * 20.0 ** 2))
        val = (w_thr * wb * (c_cf - c_obs))[hole] / FPS
        tot += val.sum()
        fa = np.array(ok_a)[Ta[:, hole].argmin(0)]; dfirst = Td[:, hole].min(0) < Ta[:, hole].min(0)
        split += [val[dfirst].sum(), val[~dfirst & (fa == r)].sum(), val[~dfirst & (fa != r)].sum()]
    return tot, split

def eval_game(args):
    source, g, sub, models = args
    d = get(source, g); Xs, V, S = kinematics(d["X"]); det, team = d["det"], d["team"]
    bvel = np.gradient(d["ball"][:, :2], axis=0) * FPS
    val, rows = [], []
    for idx, e in sub.iterrows():
        a, b, r, j, line = e.a, e.b, e.r_slot, e.d_slot, list(e.line)
        if not det[a:b + 1, [r] + line].all(): continue
        att = [k for k in range(len(team)) if team[k] == team[r] and not np.isnan(Xs[a, k, 0])]
        if r not in att or np.isnan(Xs[a:b + 1, att]).any(): continue
        dfn = [k for k in range(len(team)) if team[k] != team[r]]
        n = b - a + 1; ji = line.index(j)
        # 1. validation with the real attackers: all four defenders rolled jointly
        PL, VL = rollout(models, Xs, V, d["ball"], bvel, att, a, b, line, e.sign)
        err_r = np.linalg.norm(PL[-1] - Xs[b, line], axis=1)
        v0 = V[a, line]; t = np.arange(n) / FPS
        cv = Xs[a, line] + np.cumsum(np.r_[np.zeros((1, 4, 2)), np.repeat(v0[None], n - 1, 0)], 0)[-1] / FPS
        dec = Xs[a, line] + (v0 * 2.75 * (1 - np.exp(-(t[-1]) / 2.75)))
        lm = Xs[a, line] + np.median(v0, 0) * t[-1]
        rows.append(dict(idx=idx, match=g, engaged=e.engaged, decoy=e.decoy, err_reactive=err_r.mean(), err_cv=np.linalg.norm(cv - Xs[b, line], axis=1).mean(),
                         err_decay=np.linalg.norm(dec - Xs[b, line], axis=1).mean(), err_line=np.linalg.norm(lm - Xs[b, line], axis=1).mean(),
                         err_engaged_reactive=err_r[ji] if e.engaged else np.nan))
        if not e.decoy: continue
        # 2. reactive counterfactual: the runner does not make the run (keeps his pre-run velocity, fading over 1 s)
        ai = att.index(r); AX = Xs[a:b + 1, att].copy(); AV = V[a:b + 1, att].copy()
        v_pre = V[max(a - 5, 0), r]; vr = v_pre[None] * np.exp(-t / 1.0)[:, None]
        AV[:, ai] = vr; AX[:, ai] = Xs[a, r] + np.r_[np.zeros((1, 2)), np.cumsum(vr[:-1], 0) / FPS]
        PLc, VLc = rollout(models, Xs, V, d["ball"], bvel, att, a, b, line, e.sign, AX, AV)
        P_old, V_old = counterfactual(Xs, V, a, b, j, line)
        only_j = [None] * 4; only_j[ji] = None
        cf_old = [None] * 4; cf_old[ji] = P_old; vcf_old = [None] * 4; vcf_old[ji] = V_old
        cf_j = [None] * 4; cf_j[ji] = PLc[:, ji]; vcf_j = [None] * 4; vcf_j[ji] = VLc[:, ji]
        cf_all = [PLc[:, i] for i in range(4)]; vcf_all = [VLc[:, i] for i in range(4)]
        h_old, s_old = hole_value(Xs, V, d["ball"], att, dfn, line, a, b, e.sign, cf_old, vcf_old, r)
        h_j, s_j = hole_value(Xs, V, d["ball"], att, dfn, line, a, b, e.sign, cf_j, vcf_j, r)
        h_all, s_all = hole_value(Xs, V, d["ball"], att, dfn, line, a, b, e.sign, cf_all, vcf_all, r)
        others = [i for i in range(4) if i != ji]
        shift = np.linalg.norm(PLc[-1, others] - Xs[b, [line[i] for i in others]], axis=1).mean()
        dj = np.linalg.norm(PLc[-1, ji] - Xs[b, j]); dold = np.linalg.norm(P_old[-1] - Xs[b, j])
        val.append(dict(idx=idx, match=g, h_old=h_old, h_j=h_j, h_all=h_all, s_old=s_old, s_j=s_j, s_all=s_all,
                        others_shift=shift, cf_gap_reactive=dj, cf_gap_old=dold))
    return rows, val

if __name__ == "__main__":
    from load import match_ids as sc_ids
    from pff import match_ids as pff_ids
    sets = {"sc": (sorted(sc_ids()), pd.read_pickle("pairs.pkl")), "pff": (sorted(pff_ids()), pd.read_pickle("pff_pairs.pkl"))}
    jobs = []
    for src, (ids, P) in sets.items():
        P = P[~P.received]
        for g in ids[: len(ids) // 2]:
            s = P[P.match == g]
            s = s.drop_duplicates(["runner", "a"])
            jobs.append((src, g, s.sample(min(300, len(s)), random_state=0)))
    with ProcessPoolExecutor(2) as ex:
        parts = list(ex.map(rows_game, jobs))
    X = np.vstack([p[0] for p in parts if len(p[0])]); Y = np.vstack([p[1] for p in parts if len(p[0])])
    print("training rows", len(X), flush=True)
    models = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0).fit(X, Y[:, k]) for k in (0, 1)]
    pickle.dump(models, open("reactive_models.pkl", "wb"))
    allrows, allval = [], []
    for src, (ids, P) in sets.items():
        P = P[~P.received]; jobs = []
        for g in ids[len(ids) // 2:]:
            s = P[P.match == g]
            nd = s[~s.decoy].drop_duplicates(["runner", "a"])
            jobs.append((src, g, pd.concat([s[s.decoy], nd.sample(min(60, len(nd)), random_state=1)]), models))
        with ProcessPoolExecutor(2) as ex:
            for rws, vl in ex.map(eval_game, jobs):
                allrows += [dict(r, src=src) for r in rws]; allval += [dict(v, src=src) for v in vl]
    R, Vd = pd.DataFrame(allrows), pd.DataFrame(allval)
    R.to_pickle("reactive_rows.pkl"); Vd.to_pickle("reactive_val.pkl")
    nd = R[~R.decoy]
    print("validation, non-decoy runs (all four defenders rolled out), mean endpoint error per defender (m):")
    print(nd.groupby("src")[["err_reactive", "err_cv", "err_decay", "err_line"]].mean().round(2), "\n n =", nd.groupby("src").size().to_dict())
    print("decoys:", len(Vd))
    for k in ("h_old", "h_j", "h_all"): print(k, "median", round(Vd[k].median(), 4), "mean", round(Vd[k].mean(), 4))
    for k in ("s_old", "s_j", "s_all"):
        tot = np.sum(np.stack(Vd[k].values), 0); print(k, "split def/runner/mates", np.round(tot / tot.sum(), 3))
    print("others' counterfactual shift (m) median", round(Vd.others_shift.median(), 2))
    print("engaged defender: reactive counterfactual vs observed end gap median", round(Vd.cf_gap_reactive.median(), 2), " old", round(Vd.cf_gap_old.median(), 2))
