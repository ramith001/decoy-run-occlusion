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

fig, ax = plt.subplots(figsize=(7.5, 7.2))
pitch(ax)
f = lambda p: p * flip
ax.scatter(*f(CELLS[hole]).T, s=55, marker="s", color="#f4b400", alpha=0.45, lw=0, label="Space opened (hole)")
for s in att:
    if s != r: ax.scatter(*f(Xs[b, s]), s=45, color="#1a73e8", alpha=0.35, lw=0)
for s in dfn:
    if s != j: ax.scatter(*f(Xs[b, s]), s=45, color="#d93025", alpha=0.35, lw=0)
ax.plot(*f(Xs[a:b + 1, r]).T, color="#1a73e8", lw=2.2, label="Runner")
ax.scatter(*f(Xs[b, r]), s=80, color="#1a73e8", zorder=5)
ax.plot(*f(Xs[a:b + 1, j]).T, color="#d93025", lw=2.2, label="Engaged defender, observed")
ax.scatter(*f(Xs[b, j]), s=80, color="#d93025", zorder=5)
ax.plot(*f(P_cf).T, color="#d93025", lw=2, ls="--", label="Engaged defender, counterfactual")
ax.scatter(*f(P_cf[-1]), s=80, facecolor="white", edgecolor="#d93025", lw=2, zorder=5)
first = True
for s in line:
    if s != j:
        p = f(Xs[a:b + 1, s])
        ax.plot(*p.T, color="#d93025", lw=1.2, alpha=0.7, label="Other back-line defenders" if first else None)
        ax.annotate("", xy=p[-1], xytext=p[-4], arrowprops=dict(arrowstyle="-|>", color="#d93025", alpha=0.7, lw=1.2))
        first = False
for p in (f(Xs[a:b + 1, r]), f(Xs[a:b + 1, j])):
    ax.scatter(*p[0], s=30, facecolor="white", edgecolor="#5f6368", lw=1, zorder=6)
if not np.isnan(d["ball"][b, 0]): ax.scatter(*f(d["ball"][b, :2]), s=40, color="black", zorder=6, label="Ball (end of run)")
ax.annotate("Attacking direction", xy=(30, -32.5), xytext=(10, -32.5), arrowprops=dict(arrowstyle="->", color="#5f6368"), color="#5f6368", va="center")
ax.legend(loc="lower left", bbox_to_anchor=(0, 0.06), frameon=True, framealpha=0.9, fontsize=9)
ax.set_title(f"A decoy run of {e.dur:.1f} s: the engaged defender follows the runner\nand leaves space that the counterfactual defender would have held", fontsize=11, loc="left")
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
