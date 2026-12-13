import numpy as np, pandas as pd, warnings, sys
from concurrent.futures import ProcessPoolExecutor
from detect import detect_core, assign_groups, kinematics, FPS
from value import episode_value
from sens import decide, extrapolate
warnings.filterwarnings("ignore")
DEF = {"CB", "MCB", "LCB", "RCB", "LB", "RB", "LWB", "RWB"}

def extrap_cv(Xs, V, a, b, slots, h0):
    Xh, Vh = Xs.copy(), V.copy()
    for j in slots:
        v0 = V[h0 - 1, j]; n = b - h0 + 1
        Xh[h0:b + 1, j] = Xs[h0 - 1, j] + np.outer(np.arange(1, n + 1) / FPS, v0)
        Vh[h0:b + 1, j] = v0
    return Xh, Vh

def per_game(args):
    loader, g = args
    import importlib
    lg = importlib.import_module(loader).load_game
    d, team_of, sign = lg(g)
    return detect_core(d, team_of, sign, g)

def occl_game(args):
    loader, g, sub = args
    import importlib
    d, _, _ = importlib.import_module(loader).load_game(g)
    Xs, V, S = kinematics(d["X"]); det, team = d["det"], d["team"]
    rows, nat = [], []
    for idx, e in sub.iterrows():
        a, b, r, j, line = e.a, e.b, e.r_slot, e.d_slot, list(e.line)
        nat.append(dict(idx=idx, match=g, def_det=det[a:b + 1, j].mean(), engaged=e.engaged, decoy=e.decoy,
                        start_close=np.linalg.norm(d["X"][a, j] - d["X"][a, r]) < 5))
        if not e.engaged or not det[a:b + 1, [r] + line].all():
            continue
        truth, _ = decide(Xs, V, S, e)
        att = [s for s in range(len(team)) if team[s] == team[r]]
        dfn = [s for s in range(len(team)) if team[s] != team[r]]
        v0 = episode_value(Xs, V, d["ball"], att, dfn, r, j, line, a, b, e.sign)[0] if truth else np.nan
        for who in ("defender", "defender_cv", "whole_line"):
            for frac in (0.25, 0.5, 0.75):
                h0 = a + max(1, int(round((1 - frac) * (b - a))))
                if who == "defender_cv": Xh, Vh = extrap_cv(Xs, V, a, b, [j], h0)
                else: Xh, Vh = extrapolate(Xs, V, a, b, [j] if who == "defender" else line, line, h0)
                pred, _ = decide(Xh, Vh, S, e)
                v1 = episode_value(Xh, Vh, d["ball"], att, dfn, r, j, line, a, b, e.sign)[0] if truth else np.nan
                rows.append(dict(idx=idx, match=g, who=who, hidden=frac, truth=truth, pred=pred, v0=v0, v1=v1))
    # back-line camera coverage with the ball in the defending third
    cov = []
    gk = {t: [k for k in range(len(team)) if team[k] == t and d["role"][k] == "GK"] for t in (0, 1)}
    pidx_team = team
    for f in range(0, len(Xs), 5):
        p = d["poss_pid"][f]
        if p < 0 or np.isnan(d["ball"][f, 0]): continue
        dfd = 1 - team[p]
        on = [k for k in range(len(team)) if team[k] == dfd and d["role"][k] in DEF and not np.isnan(d["X"][f, k, 0])]
        g_on = [k for k in gk[dfd] if not np.isnan(d["X"][f, k, 0])]
        if len(on) < 3 or not g_on: continue
        goal_x = 52.5 * np.sign(d["X"][f, g_on[0], 0])
        if abs(d["ball"][f, 0] - goal_x) > 35: continue
        cov.append(dict(match=g, back_visible=det[f, on].mean()))
    return rows, nat, cov

def boot(g, stat, n=1000, seed=0):
    rng = np.random.default_rng(seed); ms = g.match.unique(); out = []
    for _ in range(n):
        s = rng.choice(ms, len(ms)); out.append(stat(pd.concat([g[g.match == m] for m in s])))
    return np.nanpercentile(out, [2.5, 97.5])

def run(loader, ids, label, tag):
    with ProcessPoolExecutor(2) as ex:
        pairs = pd.concat(list(ex.map(per_game, [(loader, g) for g in ids])), ignore_index=True)
    pairs = assign_groups(pairs)
    pairs.to_pickle(f"{tag}_pairs.pkl")
    e = pairs[pairs.engaged & ~pairs.received]
    print(f"{label}: matches {len(ids)} runs {pairs.groupby(['match','runner','a']).ngroups} pairs {len(pairs)} engaged {int(pairs.engaged.sum())} decoys {int(pairs.decoy.sum())}")
    print("observed/expected by line speed:", (e.groupby('sp_g', observed=True).decoy.mean() / 0.05).round(2).to_dict())
    sub = pairs[~pairs.received]
    jobs = [(loader, g, sub[sub.match == g]) for g in ids]
    rows, nat, cov = [], [], []
    with ProcessPoolExecutor(2) as ex:
        for r_, n_, c_ in ex.map(occl_game, jobs):
            rows += r_; nat += n_; cov += c_
    R, N, C = pd.DataFrame(rows), pd.DataFrame(nat), pd.DataFrame(cov)
    R.to_pickle(f"{tag}_sens.pkl"); N.to_pickle(f"{tag}_nat.pkl"); C.to_pickle(f"{tag}_cov.pkl")
    dec = pairs[pairs.decoy]
    vis = N.set_index("idx").def_det.reindex(dec.index)
    print("decoys with defender fully on camera:", (vis == 1).mean().round(3))
    print("fully observed engaged pairs:", R.idx.nunique(), " true decoys:", int(R.drop_duplicates('idx').truth.sum()))
    out = []
    for (who, h), g in R.groupby(["who", "hidden"]):
        t = g[g.truth]; tv = t[t.v0 > 1e-6]
        rec = t.pred.mean(); ve = np.median(np.abs(tv.v1 - tv.v0) / tv.v0)
        rl, rh = boot(t, lambda x: x.pred.mean())
        vl, vh = boot(tv, lambda x: np.median(np.abs(x.v1 - x.v0) / x.v0))
        out.append(dict(who=who, hidden=h, recall=rec, rec_lo=rl, rec_hi=rh, value_err=ve, v_lo=vl, v_hi=vh, false_pos=int((g.pred & ~g.truth).sum()), n_neg=int((~g.truth).sum())))
    print(pd.DataFrame(out).round(3).to_string())
    Nc = N[N.start_close]
    Nc["vis"] = pd.cut(Nc.def_det, [-0.01, 0.5, 0.999, 1.0], labels=["mostly hidden", "partly hidden", "fully visible"])
    print(Nc.groupby("vis", observed=True).agg(n=("decoy", "size"), engaged=("engaged", "mean"), decoy=("decoy", "mean")).round(3))
    pm = C.groupby("match").back_visible.mean()
    print("back line on camera, ball in defending third: mean %.3f range %.3f-%.3f, whole line %.3f, frames %d" % (pm.mean(), pm.min(), pm.max(), (C.back_visible == 1).mean(), len(C)))

if __name__ == "__main__":
    if sys.argv[1] == "pff":
        from pff import match_ids
        run("pff", match_ids(), "World Cup 2022", "pff")
