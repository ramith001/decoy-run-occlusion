import numpy as np, pandas as pd, warnings, sys, importlib
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")

def dist_game(args):
    loader, g, sub = args
    d, _, _ = importlib.import_module(loader).load_game(g)
    X, ball = d["X"], d["ball"]
    out = []
    for idx, e in sub.iterrows():
        bd = np.linalg.norm(X[e.a, e.d_slot] - ball[e.a, :2]) if not np.isnan(ball[e.a, 0]) else np.nan
        out.append((idx, bd, X[e.a, e.d_slot, 1]))
    return out

def run(loader, ids, tag):
    P = pd.read_pickle(f"{tag}_pairs.pkl"); N = pd.read_pickle(f"{tag}_nat.pkl").set_index("idx")
    N = N[N.start_close]
    sub = P.loc[N.index]
    with ProcessPoolExecutor(2) as ex:
        res = [r for rr in ex.map(dist_game, [(loader, g, sub[sub.match == g]) for g in ids]) for r in rr]
    D = pd.DataFrame(res, columns=["idx", "ball_dist", "y"]).set_index("idx")
    N = N.join(D)
    N["vis"] = pd.cut(N.def_det, [-0.01, 0.5, 0.999, 1.0], labels=["<50%", "50-99%", "100%"])
    N["dbin"] = pd.cut(N.ball_dist, [0, 15, 25, 35, 200], labels=["0-15 m", "15-25 m", "25-35 m", ">35 m"])
    T = N.groupby(["dbin", "vis"], observed=True).agg(n=("decoy", "size"), engaged=("engaged", "mean"), decoy=("decoy", "mean"))
    print(T.round(3))
    # distance-standardised rates: weight each visibility group to the overall distance distribution
    w = N.dbin.value_counts(normalize=True)
    std = {}
    for v, g in N.groupby("vis", observed=True):
        r = g.groupby("dbin", observed=True)[["engaged", "decoy"]].mean()
        std[v] = (r.mul(w.reindex(r.index), axis=0).sum() / w.reindex(r.index).sum()).round(4).to_dict()
    print("distance-standardised:", std)
    N.to_pickle(f"{tag}_strat.pkl")

if __name__ == "__main__":
    if sys.argv[1] == "pff":
        from pff import match_ids; run("pff", match_ids(), "pff")
