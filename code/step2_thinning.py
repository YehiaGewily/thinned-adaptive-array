"""
Step 2 - thin a 100-element, lambda/2 linear array and compare
random thinning, a genetic algorithm and convex (LP) optimisation.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from arraylib import symmetric_positions, mirror, array_factor, pattern_metrics
from thinning import (cos_matrix, psll, random_thinning, genetic_thinning,
                      convex_relaxation_thinning, reweighted_l1_sparse)
from common import FIG, RES, M, D_SPACING, U0, style

style()
C = cos_matrix(M, D_SPACING, U0)
x = symmetric_positions(M, D_SPACING)

# ---- GA: best of 5 independent runs (GA is stochastic)
ga_runs = [genetic_thinning(M, C, gens=1000, seed=s) for s in range(5)]
ga_vals = [psll(b, C)[0] for b, _ in ga_runs]
ga_best, ga_hist = ga_runs[int(np.argmin(ga_vals))]
n_on = int(ga_best.sum())                       # per half

# ---- random and convex at the same element count as the GA result
rnd_best, rnd_vals = random_thinning(M, n_on, C, trials=20000)
cvx_best, cvx_w, cvx_relaxed = convex_relaxation_thinning(M, n_on, C)

# ---- sparse tapered arrays by reweighted L1 at two SLL targets
l1 = {}
for target in (-20, -25):
    w = reweighted_l1_sparse(M, C, target)
    if w is not None:
        l1[target] = w

designs = {
    "Full (uniform, 100 el.)": np.ones(M),
    "Random thinning (best of 20k)": rnd_best,
    "Genetic algorithm": ga_best,
    "Convex relaxation + rounding": cvx_best,
}
for t, w in l1.items():
    designs[f"Reweighted-L1 sparse taper ({t} dB)"] = w

results = []
for name, h in designs.items():
    m = pattern_metrics(x, mirror(h))
    results.append({
        "design": name, "elements": int(2 * np.count_nonzero(h)),
        "fill_%": 100 * np.count_nonzero(h) / M,
        "PSLL_dB": float(psll(h, C)[0]), "HPBW_deg": m["HPBW"],
        "FNBW_deg": m["FNBW"], "D": m["D"], "D_dBi": 10 * np.log10(m["D"]),
    })

lines = [f"Step 2 - thinning a {2*M}-element d={D_SPACING} lambda array, "
         f"sidelobe region |u| >= {U0}",
         f"{'design':40s}{'elem':>6}{'fill%':>7}{'PSLL':>8}{'HPBW':>8}"
         f"{'FNBW':>8}{'D':>8}{'D dBi':>7}"]
for r in results:
    lines.append(f"{r['design']:40s}{r['elements']:6d}{r['fill_%']:7.0f}"
                 f"{r['PSLL_dB']:8.2f}{r['HPBW_deg']:8.3f}{r['FNBW_deg']:8.3f}"
                 f"{r['D']:8.1f}{r['D_dBi']:7.2f}")
lines += ["",
          f"GA, 5 runs: PSLL = " + ", ".join(f"{v:.2f}" for v in ga_vals) + " dB",
          f"Random, 20k trials at {2*n_on} el.: best {rnd_vals.min():.2f}, "
          f"median {np.median(rnd_vals):.2f}, worst {rnd_vals.max():.2f} dB",
          f"Convex LP relaxed bound: {cvx_relaxed:.2f} dB (lower bound for any "
          f"0/1 mask with {2*n_on} el. on this grid)",
          "Reweighted-L1 rows use non-uniform amplitudes (sparse taper), "
          "not on/off elements."]
txt = "\n".join(lines)
print(txt)
(RES / "step2_thinning.txt").write_text(txt + "\n")
np.savez(RES / "step2_designs.npz", x=x, ga=ga_best, rnd=rnd_best, cvx=cvx_best,
         cvx_relaxed=cvx_w, **{f"l1_{-t}": w for t, w in l1.items()})
(RES / "step2_thinning.json").write_text(json.dumps(results, indent=2))

# ---------------------------------------------------------------- figures
th = np.linspace(0, 180, 18001)


def db(w):
    a = np.abs(array_factor(x, mirror(w), th))
    return 20 * np.log10(a / a.max() + 1e-12)


# fig 2: patterns of the four on/off designs
fig, axs = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
for ax, (name, h) in zip(axs.flat, list(designs.items())[:4]):
    ax.plot(th, db(h), lw=0.9)
    p = psll(h, C)[0]
    ax.axhline(p, c="C3", ls="--", lw=0.9)
    ax.set_title(f"{name}\n{2*np.count_nonzero(h)} el., PSLL = {p:.2f} dB",
                 fontsize=9)
    ax.set_ylim(-50, 2)
for ax in axs[1]:
    ax.set_xlabel(r"$\theta$ (deg)")
for ax in axs[:, 0]:
    ax.set_ylabel("|AF| (dB)")
fig.tight_layout()
fig.savefig(FIG / "fig2_thinned_patterns.png", dpi=200)

# fig 3: element maps
names = list(designs)
fig, ax = plt.subplots(figsize=(10, 0.45 * len(names) + 0.8))
for i, name in enumerate(names):
    full = mirror(designs[name])
    on = full > 0
    sz = 18 if name.startswith("Reweighted") else 14
    if name.startswith("Reweighted"):
        sz = 16 * full[on] / full.max() + 3
    ax.scatter(x[on], np.full(on.sum(), i), s=sz, c="C0", marker="s")
    ax.scatter(x[~on], np.full((~on).sum(), i), s=6, c="lightgray", marker="s")
ax.set_yticks(range(len(names)), [f"{n} ({2*np.count_nonzero(designs[n])})"
                                  for n in names], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel(r"element position $x/\lambda$")
ax.grid(False)
ax.set_title("Element maps (gray = switched off; L1 marker size = amplitude)",
             fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "fig3_element_maps.png", dpi=200)

# fig 4: GA convergence + random-trial histogram
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
for b, h in ga_runs:
    a1.plot(h, lw=0.9)
a1.set(xlabel="generation", ylabel="best PSLL (dB)",
       title="GA convergence, 5 runs")
a2.hist(rnd_vals, bins=60, color="gray")
for lab, v, c in [("random best", rnd_vals.min(), "k"),
                  ("GA", psll(ga_best, C)[0], "C0"),
                  ("convex", psll(cvx_best, C)[0], "C2"),
                  ("LP bound", cvx_relaxed, "C3")]:
    a2.axvline(v, c=c, ls="--", label=f"{lab}: {v:.2f} dB")
a2.set(xlabel="PSLL (dB)", ylabel="count",
       title=f"20 000 random masks, {2*n_on} elements")
a2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig4_ga_convergence_random_hist.png", dpi=200)

# fig 5: PSLL vs number of elements (random best and convex) + GA point
counts = np.arange(30, M + 1, 2)
r_best, c_best, lp = [], [], []
for n in counts:
    if n == M:
        v = psll(np.ones(M), C)[0]
        r_best.append(v); c_best.append(v); lp.append(v)
        continue
    rb, rv = random_thinning(M, n, C, trials=5000, seed=1)
    cb, _, rel = convex_relaxation_thinning(M, n, C, samples=5000, seed=1)
    r_best.append(rv.min()); c_best.append(psll(cb, C)[0]); lp.append(rel)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(2 * counts, r_best, "o-", ms=3, label="random (best of 5k)")
ax.plot(2 * counts, c_best, "s-", ms=3, label="convex relaxation + rounding")
ax.plot(2 * counts, lp, ":", c="C3", label="LP relaxed bound")
ax.plot(2 * n_on, psll(ga_best, C)[0], "*", ms=14, c="C1",
        label="genetic algorithm")
for t, w in l1.items():
    ax.plot(2 * np.count_nonzero(w), t, "D", c="C4", ms=7)
ax.plot([], [], "D", c="C4", label="reweighted-L1 taper")
ax.set(xlabel="number of active elements", ylabel="peak sidelobe level (dB)",
       title="Cost vs sidelobe level")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig5_psll_vs_elements.png", dpi=200)
np.savetxt(RES / "step2_psll_vs_elements.csv",
           np.c_[2 * counts, r_best, c_best, lp], delimiter=",",
           header="elements,random_best_dB,convex_dB,lp_bound_dB", comments="")
