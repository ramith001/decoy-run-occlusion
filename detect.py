import numpy as np, pandas as pd
from scipy.ndimage import uniform_filter1d
from load import load_match, load_phases, match_ids

FPS = 10
RUN_ON, RUN_OFF = 3.98, 3.50
ENG_DIST, ENG_ANG, ENG_DUR, START_DIST = 3.0, 30.0, 0.8, 5.0
ORGANISED = {"build_up", "create", "finish"}
import os
V2 = os.environ.get("DETECT_V2") == "1"

def kinematics(X):
    Xs = X.copy()
    for j in range(X.shape[1]):
        for k in range(2):
            col = Xs[:, j, k]
            ok = ~np.isnan(col)
            if ok.sum() > 5:
                col[ok] = uniform_filter1d(col[ok], 5)
    V = np.gradient(Xs, axis=0) * FPS
    S = np.linalg.norm(V, axis=2)
    return Xs, V, S

def organised_mask(d, ph):
    F = len(d["frame"])
    fidx = {f: i for i, f in enumerate(d["frame"])}
    team_of = np.full(F, -1)
    sign = np.zeros(F)
    home = d["meta"]["home_team"]["id"]
    for _, r in ph.iterrows():
        if r.team_in_possession_phase_type not in ORGANISED:
            continue
        a, b = fidx.get(r.frame_start), fidx.get(r.frame_end)
        if a is None or b is None:
            continue
        team_of[a:b + 1] = 0 if r.team_in_possession_id == home else 1
        sign[a:b + 1] = 1 if r.attacking_side == "left_to_right" else -1
    return team_of, sign

def find_runs(S, j, mask):
    s = np.where(mask, S[:, j], 0)
    s = np.nan_to_num(s)
    runs, i, F = [], 0, len(s)
    while i < F:
        if s[i] >= RUN_ON:
            a = i
            while a > 0 and s[a - 1] < s[a] and s[a - 1] > 0 and i - a < FPS:
                a -= 1
            b = i
            while b < F - 1 and s[b + 1] >= RUN_OFF:
                b += 1
            if b - a >= 5:
                runs.append((a, b))
            i = b + 1
        else:
            i += 1
    return runs

def back_line(Xs, def_slots, gk_mask, f, sign_att):
    cand = [j for j in def_slots if not gk_mask[j] and not np.isnan(Xs[f, j, 0])]
    if len(cand) < 4:
        return []
    depth = np.array([Xs[f, j, 0] * sign_att for j in cand])
    return [cand[k] for k in np.argsort(-depth)[:4]]

def detect_match(mid):
    d = load_match(mid)
    team_of, sign = organised_mask(d, load_phases(mid))
    return detect_core(d, team_of, sign, mid)

def detect_core(d, team_of, sign, mid):
    Xs, V, S = kinematics(d["X"])
    team, role, pid = d["team"], d["role"], d["pid"]
    gk = role == "GK"
    out = []
    for t_att in (0, 1):
        att = [j for j in range(len(team)) if team[j] == t_att and not gk[j]]
        dfn = [j for j in range(len(team)) if team[j] != t_att]
        mask = team_of == t_att
        for r in att:
            for a, b in find_runs(S, r, mask):
                sg = sign[a]
                line = back_line(Xs, dfn, gk, a, sg)
                if not line:
                    continue
                received = np.any(d["poss_pid"][a:min(b + FPS, len(S))] == pid[r])
                if V2:
                    end = min(b + 3 * FPS, len(S) - 1)
                    bw = d["ball"][a:end + 1, :2]
                    near = np.linalg.norm(bw - Xs[a:end + 1, r], axis=1)
                    received = received or bool(np.nanmin(near) < 1.5) if not np.isnan(near).all() else received
                    bb = d["ball"][a:b + 1, :2]
                    if np.nanmax(np.abs(bb[:, 0])) > 52.5 or np.nanmax(np.abs(bb[:, 1])) > 34:
                        continue
                dur = (b - a) / FPS
                disp = {j: Xs[b, j] - Xs[a, j] for j in line}
                line_speed = np.nanmedian([np.nanmean(S[a:b + 1, j]) for j in line])
                for j in line:
                    if np.any(np.isnan(disp[j])):
                        continue
                    others = [disp[k] for k in line if k != j]
                    ref = np.nanmedian(others, axis=0)
                    dev = float(np.linalg.norm(disp[j] - ref))
                    start_d = np.linalg.norm(Xs[a, j] - Xs[a, r])
                    dd = np.linalg.norm(Xs[a:b + 1, j] - Xs[a:b + 1, r], axis=1)
                    vr, vj = V[a:b + 1, r], V[a:b + 1, j]
                    cosang = np.sum(vr * vj, 1) / (np.linalg.norm(vr, axis=1) * np.linalg.norm(vj, axis=1) + 1e-9)
                    eng = (dd < ENG_DIST) & (cosang > np.cos(np.radians(ENG_ANG))) & (S[a:b + 1, j] >= RUN_OFF) & (S[a:b + 1, r] >= RUN_OFF)
                    best, cur = 0, 0
                    for e in eng:
                        cur = cur + 1 if e else 0
                        best = max(best, cur)
                    engaged = bool(start_d < START_DIST and best / FPS >= ENG_DUR)
                    det_frac = float(np.mean(np.r_[d["det"][a:b + 1, r], d["det"][a:b + 1, j]]))
                    out.append(dict(match=mid, runner=int(pid[r]), defender=int(pid[j]), a=a, b=b, dur=dur,
                                    line_speed=line_speed, dev=dev, engaged=engaged, received=bool(received),
                                    det_frac=det_frac, r_slot=r, d_slot=j, line=tuple(line), sign=sg))
    return pd.DataFrame(out)

def assign_groups(df, q=0.95):
    df["sp_g"] = pd.qcut(df.line_speed, 3, labels=["slow", "mid", "fast"])
    df["du_g"] = pd.qcut(df.dur, 3, labels=["short", "mid", "long"])
    ref = df[~df.engaged].groupby(["sp_g", "du_g"], observed=True).dev.quantile(q).rename("thr")
    df = df.join(ref, on=["sp_g", "du_g"])
    df["decoy"] = df.engaged & ~df.received & (df.dev > df.thr)
    return df

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex:
        dfs = list(ex.map(detect_match, match_ids()))
    df = assign_groups(pd.concat(dfs, ignore_index=True))
    df.to_pickle("pairs.pkl")
    print("run-defender pairs:", len(df), " runs:", df.groupby(["match", "runner", "a"]).ngroups)
    print("engaged:", df.engaged.sum(), " decoys:", df.decoy.sum())
    print(df[~df.engaged].groupby(["sp_g", "du_g"], observed=True).thr.first().round(2).unstack())
    e = df[df.engaged & ~df.received]
    print("exceptional-displacement rate | engaged vs expected 5%:")
    print((e.groupby("sp_g", observed=True).decoy.mean() / 0.05).round(2))
