import numpy as np, pandas as pd, warnings, sys
from concurrent.futures import ProcessPoolExecutor
import detect, sens
from detect import assign_groups, kinematics, FPS
from load import load_match, match_ids
warnings.filterwarnings("ignore")

def setp(dur, dist, start):
    for m in (detect, sens):
        m.ENG_DUR, m.ENG_DIST, m.START_DIST = dur, dist, start

def occl(args):
    g, sub, dur, dist, start = args
    setp(dur, dist, start)
    d = load_match(g); Xs, V, S = kinematics(d["X"]); det = d["det"]
    out = []
    for _, e in sub.iterrows():
        a, b, r, j, line = e.a, e.b, e.r_slot, e.d_slot, list(e.line)
        if not det[a:b + 1, [r] + line].all(): continue
        truth, _ = sens.decide(Xs, V, S, e)
        if not truth: continue
        h0 = a + max(1, int(round(0.5 * (b - a))))
        Xh, Vh = sens.extrapolate(Xs, V, a, b, [j], line, h0)
        out.append(sens.decide(Xh, Vh, S, e)[0])
    return out

def det_match(args):
    m, dur, dist, start = args
    setp(dur, dist, start)
    return detect.detect_match(m)

if __name__ == "__main__":
    base = dict(dur=0.8, dist=3.0, start=5.0, q=0.95)
    grid = [base] + [dict(base, dur=v) for v in (0.5, 1.2)] + [dict(base, dist=v) for v in (2.0, 4.0)] + [dict(base, start=v) for v in (4.0, 6.0)] + [dict(base, q=v) for v in (0.90, 0.99)]
    rows = []
    for p in grid:
        with ProcessPoolExecutor(2) as ex:
            df = pd.concat(list(ex.map(det_match, [(m, p["dur"], p["dist"], p["start"]) for m in match_ids()])), ignore_index=True)
        df = assign_groups(df, p["q"])
        e = df[df.engaged & ~df.received]
        ratio = (e.groupby("sp_g", observed=True).decoy.mean() / (1 - p["q"])).round(2).to_dict()
        sub = df[df.decoy]
        with ProcessPoolExecutor(2) as ex:
            res = [x for xs in ex.map(occl, [(g, sub[sub.match == g], p["dur"], p["dist"], p["start"]) for g in match_ids()]) for x in xs]
        rows.append(dict(**p, engaged=int(df.engaged.sum()), decoys=int(df.decoy.sum()), slow=ratio.get("slow"), mid=ratio.get("mid"), fast=ratio.get("fast"),
                         full_obs_decoys=len(res), recall_half_hidden=np.mean(res) if res else np.nan))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_pickle("sensitivity.pkl")
