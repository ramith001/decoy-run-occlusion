import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from detect import kinematics, FPS
from value import counterfactual, arrival, control, CELLS, gx
from load import load_match
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

def pitch(ax):
    ax.set_facecolor("white")
    kw = dict(color="#9aa0a6", lw=1)
    ax.plot([-52.5, 52.5, 52.5, -52.5, -52.5], [-34, -34, 34, 34, -34], **kw)
    ax.plot([0, 0], [-34, 34], **kw)
    ax.add_patch(plt.Circle((0, 0), 9.15, fill=False, **kw))
    for s in (-1, 1):
        x = 52.5 * s
        ax.plot([x, x - 16.5 * s, x - 16.5 * s, x], [-20.16, -20.16, 20.16, 20.16], **kw)
        ax.plot([x, x - 5.5 * s, x - 5.5 * s, x], [-9.16, -9.16, 9.16, 9.16], **kw)
    ax.set_xlim(5, 53.5); ax.set_ylim(-35, 35); ax.set_aspect("equal"); ax.axis("off")

df = pd.read_pickle("pairs_valued.pkl")
cand = df[df.decoy & (df.det_frac == 1)].sort_values("hole_value", ascending=False)
e = cand.iloc[0]
d = load_match(e.match)
Xs, V, S = kinematics(d["X"])
a, b, r, j, line, sg = e.a, e.b, e.r_slot, e.d_slot, list(e.line), e.sign
flip = sg
P_cf, V_cf = counterfactual(Xs, V, a, b, j, line)
team = d["team"]
att = [s for s in range(len(team)) if team[s] == team[r] and not np.isnan(Xs[b, s, 0])]
dfn = [s for s in range(len(team)) if team[s] != team[r] and not np.isnan(Xs[b, s, 0])]
Ta = arrival(Xs[b, att], V[b, att]); Td = arrival(Xs[b, dfn], V[b, dfn])
Td_cf = Td.copy(); Td_cf[dfn.index(j)] = arrival(P_cf[-1][None], V_cf[-1][None])[0]
c_obs, c_cf = control(Ta, Td), control(Ta, Td_cf)
hole = (c_cf > 0.5) & (c_obs < c_cf - 0.1)

fig, ax = plt.subplots(figsize=(8, 7))
pitch(ax)
ax.set_xlim(18, 54); ax.set_ylim(-12, 35)
f = lambda p: p * flip
H = hole.reshape(gx.shape).astype(float)
ax.contourf(f(gx), f(np.arange(-33, 34, 2.0))[:, None] * np.ones_like(gx), H, levels=[0.5, 1.5], colors=["#fbbc04"], alpha=0.28)
ax.text(*f(CELLS[hole].mean(0)) + np.array([4.5, 4]), "Space left open", color="#b06000", fontsize=10, ha="center", weight="bold")
for s in att:
    if s != r: ax.scatter(*f(Xs[b, s]), s=40, color="#1a73e8", alpha=0.25, lw=0)
for s in dfn:
    if s != j and s not in line: ax.scatter(*f(Xs[b, s]), s=40, color="#d93025", alpha=0.25, lw=0)
others = [s for s in line if s != j]
# back line at the end of the run, with the counterfactual defender in his place
pts = np.array([f(Xs[b, s]) for s in others] + [f(P_cf[-1])])
pts = pts[np.argsort(pts[:, 1])]
ax.plot(*pts.T, color="#d93025", lw=1, ls=":", alpha=0.8)
ax.text(pts[0, 0] - 1.2, pts[0, 1] - 2.2, "Back line at the end, with the defender\nwhere he would have been", color="#d93025", fontsize=9, ha="center")
for s in others:
    ax.scatter(*f(Xs[a, s]), s=40, facecolor="white", edgecolor="#d93025", lw=1, alpha=0.8)
    ax.annotate("", xy=f(Xs[b, s]), xytext=f(Xs[a, s]), arrowprops=dict(arrowstyle="-|>", color="#d93025", lw=1.2, alpha=0.8, shrinkA=4, shrinkB=4))
    ax.scatter(*f(Xs[b, s]), s=55, color="#d93025", alpha=0.8, zorder=4)
def path(p, color, ls="-", lw=2.4):
    ax.plot(*p[:-2].T, color=color, lw=lw, ls=ls)
    ax.annotate("", xy=p[-1], xytext=p[-3], arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=16))
    ax.scatter(*p[0], s=45, facecolor="white", edgecolor=color, lw=1.5, zorder=6)
pr, pj, pc = f(Xs[a:b + 1, r]), f(Xs[a:b + 1, j]), f(P_cf)
path(pr, "#1a73e8"); path(pj, "#d93025")
ax.plot([pc[0, 0], pc[-1, 0]], [pc[0, 1], pc[-1, 1]], color="#d93025", lw=1.6, ls="--")
ax.scatter(*pc[-1], s=90, facecolor="white", edgecolor="#d93025", lw=2, zorder=7)
ax.text(*pr[0] + np.array([-1.0, 1.6]), "Start", fontsize=9, color="#5f6368", ha="center")
ax.text(*pr[len(pr) // 2] + np.array([-5.5, 0]), "Runner", color="#1a73e8", fontsize=10, weight="bold", ha="center")
ax.text(*pj[-1] + np.array([2.0, 0.5]), "Defender follows him", color="#d93025", fontsize=10, weight="bold", ha="left", va="center")
ax.text(*pc[-1] + np.array([2.0, 1.0]), "Where the defender\nwould have been", color="#d93025", fontsize=9, ha="left", va="bottom")
if not np.isnan(d["ball"][b, 0]):
    ax.scatter(*f(d["ball"][b, :2]), s=40, color="black", zorder=6)
    ax.text(*f(d["ball"][b, :2]) + np.array([0, -2.0]), "Ball", fontsize=9, ha="center")
ax.annotate("Attacking direction", xy=(36, -10.5), xytext=(20, -10.5), arrowprops=dict(arrowstyle="->", color="#5f6368"), color="#5f6368", va="center", fontsize=9)
ax.set_title(f"A {e.dur:.1f} s decoy run: the defender follows the runner out of his line,\nand the space he would have covered is left open", fontsize=11, loc="left")
fig.tight_layout(); fig.savefig("figures/fig1_decoy_example.png", dpi=180); plt.close(fig)

R = pd.read_pickle("sens_all.pkl")
rng = np.random.default_rng(0)
labels = {"defender": "Defender hidden, line drift", "defender_cv": "Defender hidden, constant velocity", "whole_line": "Whole line hidden, line drift"}
cols = {"defender": "#d93025", "defender_cv": "#1a73e8", "whole_line": "#e37400"}
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for who in labels:
    xs, rec, lo, hi, ve, vlo, vhi = [0], [1], [1], [1], [0], [0], [0]
    for h in (0.25, 0.5, 0.75):
        g = R[(R.who == who) & (R.hidden == h)]
        t = g[g.truth]; ms = t.match.unique()
        boot = []; bootv = []
        for _ in range(500):
            s = rng.choice(ms, len(ms)); gb = pd.concat([t[t.match == m] for m in s])
            boot.append(gb.pred.mean()); tv = gb[gb.v0 > 1e-6]; bootv.append(np.median(np.abs(tv.v1 - tv.v0) / tv.v0))
        tv = t[t.v0 > 1e-6]
        xs.append(h * 100); rec.append(t.pred.mean()); lo.append(np.percentile(boot, 2.5)); hi.append(np.percentile(boot, 97.5))
        ve.append(np.median(np.abs(tv.v1 - tv.v0) / tv.v0)); vlo.append(np.percentile(bootv, 2.5)); vhi.append(np.percentile(bootv, 97.5))
    for ax, y, l, u in ((axs[0], rec, lo, hi), (axs[1], ve, vlo, vhi)):
        y, l, u = np.array(y) * 100, np.array(l) * 100, np.array(u) * 100
        ax.plot(xs, y, "-o", color=cols[who], label=labels[who], ms=4)
        ax.fill_between(xs, l, u, color=cols[who], alpha=0.12, lw=0)
for ax, t in zip(axs, ("Decoy runs still detected (%)", "Median error in hole value (%)")):
    ax.set_xlabel("Share of the run hidden (%)"); ax.set_title(t, loc="left", fontsize=11)
    ax.set_xticks([0, 25, 50, 75]); ax.set_ylim(0, 100); ax.grid(alpha=0.25)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig("figures/fig2_occlusion.png", dpi=180); plt.close(fig)
print(e.match, e.dur, e.hole_value)
