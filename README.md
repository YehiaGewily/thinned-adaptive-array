# Thinned Adaptive Arrays in a Jamming Environment

**Question:** can you remove about a fifth of a linear array's elements to save hardware, and still reject jammers?

**Answer:** yes, with adaptive nulling. Thinning a 100-element array to 78 elements raises the sidelobes. Without adaptation, that makes the array about 13 dB worse than the full array at the median jammer angle. With MVDR adaptive beamforming, the only difference that remains is the array-gain loss, 10·log₁₀(100/78) = 1.1 dB.

Antenna Theory course project, Prof. Dr. Said El-Khamy, Alexandria University.
Yehia Said Gewily (21010705) · Ahmed Mahmoud Farag (21010184).

## What's inside

| Part | What it does |
|---|---|
| **Validation** | Checks the array-factor code against the textbook uniform-array results (Balanis, Ch. 6): HPBW, FNBW, SLL and exact directivity. |
| **Thinning** | Thins a 100-element λ/2 symmetric array (edge elements kept) using random search, a genetic algorithm, and convex LP relaxation with randomized rounding. A reweighted-L1 sparse tapered array is included for comparison. |
| **Jamming** | Runs MVDR with exact and sample covariance (SMI), and compares null depths, output SINR, SINR loss against jammer angle, and SMI convergence. |
| **Interactive simulator** | `interactive/thinned_array_lab.html` is a real-time, snapshot-level adaptive array simulation. It offers isotropic or dipole elements, live GA thinning, moving jammers, three processors (sample-matrix MVDR/MPDR, Frost LMS, and the optimum), constellations, and SINR over time. It also runs experiments checked against theory: Reed–Mallett–Brennan convergence, a jammer-angle sweep, and pointing-error self-nulling. Open it in any browser; no install or internet is needed. |

## Key results (78 of 100 elements, d = λ/2)

| Design | Peak sidelobe | HPBW | Directivity |
|---|---|---|---|
| Full uniform (100 el.) | −13.27 dB | 1.015° | 20.0 dBi |
| Random thinning (best of 20 000) | −18.53 dB | 1.117° | 18.9 dBi |
| Genetic algorithm | **−21.05 dB** | 1.172° | 18.9 dBi |
| Convex relaxation + rounding | −20.37 dB | 1.203° | 18.9 dBi |
| LP relaxation bound (no 0/1 mask of 78 el. can beat it) | −23.56 dB | | |

## Run

```bash
pip install -r requirements.txt
cd code
python run_all.py        # ~30 s; writes figures/ and results/
```

## Layout

```
code/          arraylib.py (array factor, metrics), thinning.py (methods), step1-3 scripts, run_all.py
figures/       fig1-fig8 (PNG)
results/       numeric results (txt, csv, json, npz)
interactive/   thinned_array_lab.html (real-time simulator)
```

## Limitations

- The Python analysis uses isotropic elements; the interactive simulator adds dipole element patterns.
- Mutual coupling between elements is not modelled.
- Thinning is optimized at broadside on a sampled u-grid.

## References

- C. A. Balanis, *Antenna Theory: Analysis and Design*, Wiley.
- I. S. Reed, J. D. Mallett, L. E. Brennan, "Rapid convergence rate in adaptive arrays," *IEEE Trans. AES*, 1974.
- O. L. Frost, "An algorithm for linearly constrained adaptive array processing," *Proc. IEEE*, 1972.
- H. Cox, "Resolving power and sensitivity to mismatch of optimum array processors," *JASA*, 1973.
- R. L. Haupt, "Thinned arrays using genetic algorithms," *IEEE Trans. Antennas Propag.*, 1994.
