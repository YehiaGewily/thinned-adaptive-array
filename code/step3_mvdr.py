"""
Step 3 - adaptive jammer nulling (MVDR) on the thinned array.
Question: does the GA-thinned array (78 elements) keep the ability to null
jammers, and what does thinning cost in output SINR?

MVDR:  w = R^-1 a0 / (a0^H R^-1 a0),   R = noise + jammer covariance
Output SINR = sigma_s^2 |w^H a0|^2 / (w^H R w)
"""
import numpy as np
import matplotlib.pyplot as plt
from arraylib import steering, mirror
from common import FIG, RES, M, D_SPACING, style

style()
d = np.load(RES / "step2_designs.npz")
x_full = d["x"]
arrays = {
    "Full array (100 el.)": x_full,
    "GA-thinned (78 el.)": x_full[mirror(d["ga"]) > 0],
    "Random-thinned (78 el.)": x_full[mirror(d["rnd"]) > 0],
}

THETA0 = 90.0                    # look direction (broadside)
JAMMERS = [72.0, 97.0, 130.0]    # jammer angles (deg)
INR_DB = 30.0                    # per-element jammer-to-noise ratio
SNR_DB = 0.0                     # per-element signal-to-noise ratio
sn2 = 1.0                        # noise power
sj2 = sn2 * 10 ** (INR_DB / 10)
ss2 = sn2 * 10 ** (SNR_DB / 10)


def covariance(x, jam_deg):
    A = steering(x, jam_deg)
    return sn2 * np.eye(len(x)) + sj2 * A @ A.conj().T


def mvdr(R, a0):
    Ri_a = np.linalg.solve(R, a0)
    return Ri_a / (a0.conj() @ Ri_a)


def sinr(w, R, a0):
    return ss2 * np.abs(w.conj() @ a0) ** 2 / np.real(w.conj() @ R @ w)


def pattern_db(w, x, th):
    p = np.abs(w.conj() @ steering(x, th))
    return 20 * np.log10(p / np.abs(w.conj() @ steering(x, THETA0)[:, 0]) + 1e-15)


def smi_weights(x, a0, K=200, seed=0):
    """MVDR from K snapshots (sample covariance + 1x-noise diagonal loading)."""
    r = np.random.default_rng(seed)
    A = steering(x, JAMMERS)
    J = np.sqrt(sj2 / 2) * (r.standard_normal((len(JAMMERS), K))
                            + 1j * r.standard_normal((len(JAMMERS), K)))
    n = np.sqrt(sn2 / 2) * (r.standard_normal((len(x), K))
                            + 1j * r.standard_normal((len(x), K)))
    X = A @ J + n
    return mvdr(X @ X.conj().T / K + sn2 * np.eye(len(x)), a0)


th = np.linspace(0, 180, 18001)
lines = [f"Step 3 - MVDR, look {THETA0} deg, jammers at {JAMMERS} deg, "
         f"INR {INR_DB} dB, SNR {SNR_DB} dB per element", ""]
store = {}
for name, x in arrays.items():
    N = len(x)
    a0 = steering(x, THETA0)[:, 0]
    R = covariance(x, JAMMERS)
    w_q = a0 / N                                 # quiescent (uniform) weights
    w_a = mvdr(R, a0)
    w_s = smi_weights(x, a0)
    store[name] = (x, w_q, w_s)
    nulls_s = [pattern_db(w_s, x, j)[0] for j in JAMMERS]
    s_s = 10 * np.log10(sinr(w_s, R, a0))
    nulls_q = [pattern_db(w_q, x, j)[0] for j in JAMMERS]
    nulls_a = [pattern_db(w_a, x, j)[0] for j in JAMMERS]
    s_free = 10 * np.log10(N * ss2 / sn2)        # interference-free optimum
    s_q = 10 * np.log10(sinr(w_q, R, a0))
    s_a = 10 * np.log10(sinr(w_a, R, a0))
    lines += [f"{name}",
              f"  quiescent response at jammers (dB): "
              + ", ".join(f"{v:7.1f}" for v in nulls_q),
              f"  MVDR exact-R null depth      (dB): "
              + ", ".join(f"{v:7.1f}" for v in nulls_a),
              f"  MVDR SMI (K=200) null depth  (dB): "
              + ", ".join(f"{v:7.1f}" for v in nulls_s),
              f"  SINR: no-jammer optimum {s_free:6.2f} dB | quiescent "
              f"{s_q:6.2f} dB | MVDR {s_a:6.2f} dB | loss vs optimum "
              f"{s_free - s_a:5.2f} dB | SMI K=200 {s_s:6.2f} dB", ""]

# ---- fig 6: quiescent vs adapted patterns (full and GA-thinned)
fig, axs = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True)
for ax, name in zip(axs, ["Full array (100 el.)", "GA-thinned (78 el.)"]):
    x, w_q, w_a = store[name]
    ax.plot(th, pattern_db(w_q, x, th), c="gray", lw=0.8, label="quiescent")
    ax.plot(th, pattern_db(w_a, x, th), c="C0", lw=1.0, label="MVDR adapted (SMI, K=200)")
    for j in JAMMERS:
        ax.axvline(j, c="C3", ls="--", lw=0.9)
    ax.set(ylim=(-80, 3), ylabel="gain (dB)", title=name)
    ax.legend(loc="lower left", fontsize=8)
axs[1].set_xlabel(r"$\theta$ (deg)   (red dashed = jammers)")
fig.tight_layout()
fig.savefig(FIG / "fig6_mvdr_patterns.png", dpi=200)

# ---- fig 7: SINR loss vs angle of a single jammer
sweep = np.linspace(80, 100, 1001)
fig, ax = plt.subplots(figsize=(8, 3.8))
for name, (x, _, _) in store.items():
    N = len(x)
    a0 = steering(x, THETA0)[:, 0]
    loss = []
    for j in sweep:
        R = covariance(x, [j])
        loss.append(10 * np.log10(N * ss2 / sn2) - 10 * np.log10(sinr(mvdr(R, a0), R, a0)))
    ax.plot(sweep, loss, lw=1, label=name)
    np.savetxt(RES / f"step3_sinr_loss_{name.split()[0].lower()}.csv",
               np.c_[sweep, loss], delimiter=",", header="jammer_deg,loss_dB",
               comments="")
ax.set(xlabel=r"single-jammer angle $\theta_J$ (deg)",
       ylabel="SINR loss vs no-jammer (dB)", ylim=(-0.5, 25), xlim=(80, 100),
       title=f"MVDR SINR loss for one {INR_DB:.0f} dB jammer (look = 90°)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig7_sinr_loss_vs_jammer_angle.png", dpi=200)

# ---- fig 8: sample-matrix inversion (SMI) - SINR vs number of snapshots
rng = np.random.default_rng(0)
Ks = np.unique(np.logspace(np.log10(110), np.log10(2000), 14).astype(int))
trials = 40
fig, ax = plt.subplots(figsize=(7, 3.8))
smi_lines = ["", "SMI (sample covariance, diagonal loading 1x noise) - mean SINR loss (dB) vs snapshots K"]
for name in ["Full array (100 el.)", "GA-thinned (78 el.)"]:
    x = store[name][0]
    N = len(x)
    a0 = steering(x, THETA0)[:, 0]
    A = steering(x, JAMMERS)
    R = covariance(x, JAMMERS)
    s_opt = sinr(mvdr(R, a0), R, a0)
    mean_loss = []
    for K in Ks:
        vals = []
        for _ in range(trials):
            J = np.sqrt(sj2 / 2) * (rng.standard_normal((len(JAMMERS), K))
                                    + 1j * rng.standard_normal((len(JAMMERS), K)))
            n = np.sqrt(sn2 / 2) * (rng.standard_normal((N, K))
                                    + 1j * rng.standard_normal((N, K)))
            X = A @ J + n
            Rs = X @ X.conj().T / K + sn2 * np.eye(N)   # diagonal loading
            vals.append(sinr(mvdr(Rs, a0), R, a0) / s_opt)
        mean_loss.append(-10 * np.log10(np.mean(vals)))
    ax.semilogx(Ks, mean_loss, "o-", ms=3, label=name)
    smi_lines.append(f"  {name}: " + ", ".join(f"K={k}: {v:.2f}" for k, v in zip(Ks, mean_loss)))
ax.set(xlabel="snapshots K", ylabel="SINR loss vs ideal MVDR (dB)",
       title="Adaptive convergence with estimated covariance (SMI)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig8_smi_convergence.png", dpi=200)

txt = "\n".join(lines + smi_lines)
print(txt)
(RES / "step3_mvdr.txt").write_text(txt + "\n")
