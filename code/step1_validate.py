"""
Step 1 - validate the array-factor code against textbook uniform-array results
(Balanis, Antenna Theory, Ch. 6) before trusting it for thinning.
"""
import numpy as np
import matplotlib.pyplot as plt
from arraylib import (array_factor, pattern_metrics, directivity,
                      directivity_numeric)
from common import FIG, RES, style

style()
rows = []
for N, d in [(10, 0.5), (10, 0.25), (20, 0.5), (100, 0.5)]:
    x = (np.arange(N) - (N - 1) / 2) * d
    w = np.ones(N)
    m = pattern_metrics(x, w)
    # textbook (Balanis Table 6.1, broadside, large-N approximations)
    hpbw_tb = 2 * (90 - np.degrees(np.arccos(1.391 / (np.pi * N * d))))
    fnbw_tb = 2 * (90 - np.degrees(np.arccos(1 / (N * d))))
    D_tb = 2 * N * d
    rows.append((N, d, m["HPBW"], hpbw_tb, m["FNBW"], fnbw_tb,
                 m["SLL"], m["D"], directivity_numeric(x, w), D_tb))

hdr = ("N", "d/lam", "HPBW", "HPBW_tb", "FNBW", "FNBW_tb", "SLL_dB",
       "D_exact", "D_numeric", "D_tb=2Nd")
lines = ["Step 1 - uniform broadside array, code vs textbook",
         "  ".join(f"{h:>9}" for h in hdr)]
for r in rows:
    lines.append("  ".join(f"{v:9.3f}" if isinstance(v, float) else f"{v:9d}"
                           for v in r))
lines.append("Textbook SLL for large N: -13.26 dB (N=10 exact value is -12.97 dB).")
lines.append("D_tb = 2Nd/lambda is the large-N approximation; D_exact uses the closed-form sinc sum.")
txt = "\n".join(lines)
print(txt)
(RES / "step1_validation.txt").write_text(txt + "\n")

# figure: N = 10, d = lambda/2 with textbook markers
N, d = 10, 0.5
x = (np.arange(N) - (N - 1) / 2) * d
th = np.linspace(0, 180, 3601)
af = np.abs(array_factor(x, np.ones(N), th))
af_db = 20 * np.log10(af / af.max() + 1e-12)
m = pattern_metrics(x, np.ones(N))
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(th, af_db, lw=1.6)
ax.axhline(-3, ls=":", c="gray")
ax.axhline(-13.26, ls="--", c="C3", lw=1, label="textbook SLL -13.26 dB")
for s in (-1, 1):
    ax.axvline(90 + s * m["FNBW"] / 2, ls=":", c="C2", lw=1)
ax.set(xlim=(0, 180), ylim=(-50, 2), xlabel=r"$\theta$ (deg)",
       ylabel="|AF| (dB)",
       title=f"Uniform array N={N}, d=λ/2: HPBW={m['HPBW']:.2f}°, "
             f"FNBW={m['FNBW']:.2f}°, D={m['D']:.2f}")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "fig1_validation_uniform_N10.png", dpi=200)
