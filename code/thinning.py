"""
thinning.py - three ways to thin a symmetric 2M-element, lambda/2 linear array.

All methods work on the half array (centre -> edge, M on/off bits) and keep the
outermost element ON so the aperture (and therefore the beamwidth) is preserved.
For a symmetric, real-weighted array the broadside AF is real:
    AF(u) = 2 * sum_m w_m cos(2*pi*x_m*u),  x_m = (m - 1/2) d
so the peak sidelobe is a max over a linear function of w - which is what makes
the convex formulation possible.
"""
import numpy as np
import cvxpy as cp


def cos_matrix(M, d, u0, nu=1500):
    """C[m, k] = 2 cos(2 pi x_m u_k) on the sidelobe region u0 <= u <= 1."""
    xm = (np.arange(1, M + 1) - 0.5) * d
    u = np.linspace(u0, 1, nu)
    return 2 * np.cos(2 * np.pi * np.outer(xm, u))


def psll(half, C):
    """Peak sidelobe level (dB) for one or many half-masks (rows)."""
    half = np.atleast_2d(half).astype(float)
    af = np.abs(half @ C).max(axis=1)
    peak = 2 * half.sum(axis=1)
    return 20 * np.log10(af / peak)


# ---------------------------------------------------------------- random
def random_thinning(M, n_on, C, trials=20000, seed=0):
    """Best of `trials` random masks with exactly n_on elements on per half
    (edge element always on). Returns best mask and the PSLL of every trial."""
    rng = np.random.default_rng(seed)
    masks = np.zeros((trials, M))
    masks[:, -1] = 1
    for t in range(trials):
        masks[t, rng.choice(M - 1, n_on - 1, replace=False)] = 1
    vals = np.concatenate([psll(masks[i:i + 2000], C)
                           for i in range(0, trials, 2000)])
    return masks[np.argmin(vals)], vals


# ---------------------------------------------------------------- GA
def genetic_thinning(M, C, pop=120, gens=400, pc=0.9, pm=None, seed=0):
    """Binary GA (tournament selection, uniform crossover, bit-flip mutation,
    elitism). Fitness = PSLL in dB (minimised). Edge bit fixed to 1."""
    rng = np.random.default_rng(seed)
    pm = pm or 1.0 / M
    P = (rng.random((pop, M)) < 0.75).astype(float)
    P[:, -1] = 1
    f = psll(P, C)
    history = []
    for g in range(gens):
        # tournament selection (size 2)
        a, b = rng.integers(pop, size=(2, pop))
        parents = np.where((f[a] < f[b])[:, None], P[a], P[b])
        # uniform crossover on consecutive pairs
        kids = parents.copy()
        for i in range(0, pop - 1, 2):
            if rng.random() < pc:
                swap = rng.random(M) < 0.5
                kids[i, swap], kids[i + 1, swap] = parents[i + 1, swap], parents[i, swap]
        # mutation
        flip = rng.random(kids.shape) < pm
        kids = np.abs(kids - flip)
        kids[:, -1] = 1
        kids[kids.sum(1) == 0, 0] = 1
        fk = psll(kids, C)
        # elitism: keep the best 2 of the old generation
        elite = np.argsort(f)[:2]
        worst = np.argsort(fk)[-2:]
        kids[worst], fk[worst] = P[elite], f[elite]
        P, f = kids, fk
        history.append(f.min())
    best = P[np.argmin(f)]
    return best, np.array(history)


# ---------------------------------------------------------------- convex
def convex_relaxation_thinning(M, n_on, C, samples=20000, seed=0):
    """LP relaxation of the 0/1 thinning problem:
         min t  s.t. |C^T w| <= t,  sum(w) = n_on,  0 <= w <= 1,  w_edge = 1
    then randomised rounding: draw masks with P(on) = w*, keep the best.
    Returns (best binary mask, relaxed w*, relaxed PSLL in dB)."""
    w = cp.Variable(M)
    t = cp.Variable()
    cons = [C.T @ w <= t, -C.T @ w <= t, cp.sum(w) == n_on,
            w >= 0, w <= 1, w[M - 1] == 1]
    cp.Problem(cp.Minimize(t), cons).solve(solver=cp.HIGHS)
    wr = np.clip(w.value, 0, 1)
    relaxed_db = 20 * np.log10(t.value / (2 * n_on))

    # rounding that keeps exactly n_on elements: sample n_on-1 of the M-1
    # inner elements without replacement, with probability ~ w* (Gumbel top-k)
    rng = np.random.default_rng(seed)
    keys = np.log(wr[:-1] + 1e-9) - np.log(-np.log(rng.random((samples, M - 1))))
    top = np.argsort(-keys, axis=1)[:, :n_on - 1]
    masks = np.zeros((samples, M))
    np.put_along_axis(masks, top, 1, axis=1)
    masks[:, -1] = 1
    vals = np.concatenate([psll(masks[i:i + 2000], C)
                           for i in range(0, samples, 2000)])
    return masks[np.argmin(vals)], wr, relaxed_db


def reweighted_l1_sparse(M, C, sll_db, iters=8, eps=1e-3, tol=1e-3):
    """Sparse *tapered* array by iteratively reweighted L1 (Candes et al.):
         min sum_m z_m |w_m|  s.t. sum(2w) = 1,  |C^T w| <= 10^(sll/20)
    Amplitudes are free (not on/off), so this answers: how few elements do
    you need if you are also allowed an amplitude taper?"""
    lim = 10 ** (sll_db / 20)
    z = np.ones(M)
    for _ in range(iters):
        w = cp.Variable(M)
        cons = [2 * cp.sum(w) == 1, C.T @ w <= lim, -C.T @ w <= lim,
                w >= 0]
        prob = cp.Problem(cp.Minimize(z @ w), cons)
        prob.solve(solver=cp.HIGHS)
        if w.value is None:          # target SLL not reachable with this aperture
            return None
        wv = np.maximum(w.value, 0)
        z = 1 / (wv + eps * wv.max())
    wv[wv < tol * wv.max()] = 0
    return wv
