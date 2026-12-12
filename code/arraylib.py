"""
arraylib.py - array factor and pattern metrics for linear arrays.

Convention (Balanis): array along the z-axis, theta measured from the axis,
broadside at theta = 90 deg, u = cos(theta). Element positions are in
wavelengths, elements are isotropic.

    AF(theta) = sum_n w_n * exp(j*2*pi*x_n*cos(theta))
"""
import numpy as np

K = 2 * np.pi  # wavenumber for lambda = 1


def steering(x, theta_deg):
    """Steering matrix a(theta), shape (len(x), len(theta))."""
    u = np.cos(np.deg2rad(np.atleast_1d(theta_deg)))
    return np.exp(1j * K * np.outer(x, u))


def array_factor(x, w, theta_deg):
    """Complex AF on a theta grid. Uses AF = w^T a (no conjugate) so that
    uniform weights w = 1 give the usual textbook broadside pattern."""
    return np.asarray(w) @ steering(x, theta_deg)


def symmetric_positions(M, d=0.5):
    """2M elements, symmetric about the origin: x = +/-(m - 1/2) d."""
    half = (np.arange(1, M + 1) - 0.5) * d
    return np.concatenate([-half[::-1], half])


def mirror(half_mask):
    """Expand a half-array (centre -> edge) vector to the full symmetric array."""
    h = np.asarray(half_mask)
    return np.concatenate([h[::-1], h])


def directivity(x, w):
    """Exact directivity of a linear array of isotropic elements:
    D = |sum w|^2 / sum_mn w_m w_n* sinc(2 (x_m - x_n))   (broadside peak).
    np.sinc(t) = sin(pi t)/(pi t), so sinc(2*dx) = sin(k dx)/(k dx) for lambda=1.
    Valid for a beam peak at broadside with real, in-phase weights."""
    w = np.asarray(w, dtype=complex)
    dx = x[:, None] - x[None, :]
    G = np.sinc(2 * dx)
    return float(np.abs(w.sum()) ** 2 / np.real(w @ G @ w.conj()))


def directivity_numeric(x, w, n=200001):
    """Same quantity by direct integration, used as a cross-check."""
    th = np.linspace(0, 180, n)
    P = np.abs(array_factor(x, w, th)) ** 2
    integral = np.trapezoid(P * np.sin(np.deg2rad(th)), np.deg2rad(th))
    return float(2 * P.max() / integral)


def pattern_metrics(x, w, step=0.002):
    """HPBW, FNBW and peak SLL of the main beam, measured on a fine theta grid.
    Returns a dict (angles in degrees, SLL in dB)."""
    th = np.arange(0, 180 + step / 2, step)
    P = np.abs(array_factor(x, w, th))
    P = P / P.max()
    ipk = int(np.argmax(P))

    # first nulls: walk outward from the peak until the pattern stops falling
    def walk(direction):
        i = ipk
        while 0 < i < len(P) - 1 and P[i + direction] <= P[i]:
            i += direction
        return i

    iL, iR = walk(-1), walk(+1)

    # half-power points with linear interpolation
    def half_power(direction):
        i = ipk
        lim = 1 / np.sqrt(2)
        while P[i + direction] >= lim:
            i += direction
        a, b = P[i], P[i + direction]
        return th[i] + direction * step * (a - lim) / (a - b)

    hpbw = abs(half_power(+1) - half_power(-1))
    fnbw = th[iR] - th[iL]
    side = np.concatenate([P[:iL], P[iR + 1:]])
    sll = 20 * np.log10(side.max()) if side.size else -np.inf
    return {"HPBW": hpbw, "FNBW": fnbw, "SLL": sll,
            "D": directivity(x, w), "peak_theta": th[ipk]}


def peak_sll_u(x, w, u0, nu=4001):
    """Peak sidelobe (dB) over the region u0 <= |u| <= 1, relative to AF(u=0).
    This is the cost the thinning methods optimise."""
    u = np.linspace(u0, 1, nu)
    u = np.concatenate([-u[::-1], u])
    af = np.abs(np.asarray(w) @ np.exp(1j * K * np.outer(x, u)))
    return 20 * np.log10(af.max() / abs(np.sum(w)))
