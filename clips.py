import numpy as np, pandas as pd, json, warnings
from learned import get
warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)
sets = [("sc", pd.read_pickle("pairs.pkl")), ("pff", pd.read_pickle("pff_pairs.pkl"))]
picks = []
for src, P in sets:
    P = P[~P.received]
    pos = P[P.decoy].sample(20, random_state=1)
    neg = P[P.engaged & ~P.decoy].sample(20, random_state=2)
    picks += [(src, r, True) for _, r in pos.iterrows()] + [(src, r, False) for _, r in neg.iterrows()]
order = rng.permutation(len(picks))
clips, key = [], []
cache = {}
for n, k in enumerate(order, 1):
    src, e, truth = picks[k]
    if (src, e.match) not in cache:
        cache = {(src, e.match): get(src, e.match)}
    d = cache[(src, e.match)]
    a0, b1 = max(e.a - 20, 0), min(e.b + 20, len(d["X"]) - 1)
    X = d["X"][a0:b1 + 1] * np.array([e.sign, 1.0]); B = d["ball"][a0:b1 + 1, :2] * np.array([e.sign, 1.0])
    team = d["team"]; att = team[e.r_slot]
    players = []
    for s in range(len(team)):
        if np.isnan(X[:, s, 0]).all(): continue
        players.append(dict(t="a" if team[s] == att else "d", hl="runner" if s == e.r_slot else ("defender" if s == e.d_slot else ""),
                            xy=[[None if np.isnan(v) else round(float(v), 1) for v in p] for p in X[:, s]]))
    clips.append(dict(id=f"clip_{n:02d}", start=int(e.a - a0), end=int(e.b - a0), players=players,
                      ball=[[None if np.isnan(v) else round(float(v), 1) for v in p] for p in B]))
    key.append(dict(clip=f"clip_{n:02d}", source=src, match=str(e.match), a=int(e.a), runner=int(e.runner), defender=int(e.defender), detector_decoy=bool(truth)))
json.dump(clips, open("clips.json", "w"), separators=(",", ":"))
pd.DataFrame(key).to_csv("clips_key.csv", index=False)
print(len(clips), "clips", round(len(json.dumps(clips)) / 1e6, 2), "MB")
