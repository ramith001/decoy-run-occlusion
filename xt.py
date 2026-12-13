import json, glob, numpy as np, os
SB = os.environ.get("STATSBOMB_DATA", "statsbomb-open-data/data")
NX, NY = 16, 12

def cell(x, y):
    return min(int(x / 120 * NX), NX - 1), min(int(y / 80 * NY), NY - 1)

def build(files):
    shots = np.zeros((NX, NY)); goals = np.zeros((NX, NY)); moves = np.zeros((NX, NY))
    trans = np.zeros((NX, NY, NX, NY))
    for f in files:
        for e in json.load(open(f)):
            t = e["type"]["name"]
            if "location" not in e: continue
            x0, y0 = e["location"][:2]; i, j = cell(x0, y0)
            if t == "Shot":
                shots[i, j] += 1
                if e["shot"]["outcome"]["name"] == "Goal": goals[i, j] += 1
            elif t in ("Pass", "Carry"):
                moves[i, j] += 1
                key = "pass" if t == "Pass" else "carry"
                ok = t == "Carry" or "outcome" not in e["pass"]
                if ok and "end_location" in e[key]:
                    k, l = cell(*e[key]["end_location"][:2]); trans[i, j, k, l] += 1
    tot = shots + moves
    s = np.divide(shots, tot, out=np.zeros_like(tot), where=tot > 0)
    m = np.divide(moves, tot, out=np.zeros_like(tot), where=tot > 0)
    g = np.divide(goals, shots, out=np.zeros_like(shots), where=shots > 0)
    T = np.divide(trans, moves[:, :, None, None], out=np.zeros_like(trans), where=moves[:, :, None, None] > 0)
    xt = np.zeros((NX, NY))
    for _ in range(30):
        xt = s * g + m * np.einsum("ijkl,kl->ij", T, xt)
    return xt, int(shots.sum()), int(moves.sum())

if __name__ == "__main__":
    files = sorted(glob.glob(f"{SB}/events/*.json"))
    xt, ns, nm = build(files)
    np.save("xt_grid.npy", xt)
    print("matches", len(files), "shots", ns, "moves", nm, "max xT %.3f" % xt.max())
    print(np.round(xt.T[::-1] * 100, 1)[:, 8:])
