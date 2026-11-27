"""Stage EP: the multi-zero cluster hidden at the floor of a valley, and its deep-valley limit.   Python 3.11 grammar.  Model: Claude Fable 5.2 (claude-fable-5-2).

Product cluster with zeros y_1..y_n (n two-point factors of width d):
   p_A(y) = kappa phi(y) prod_i 2 cosh(d (y - y_i)/2),     N(y) = kappa phi(y) prod_i 2 sinh(d (y - y_i)/2),     g = N/p_A = prod_i tanh(d (y - y_i)/2).
It is a genuine state: atoms at x_j = (2j - n) d/2 (j = 0..n) with weights ~ P_j exp(x_j^2/2) and marks m_j = C_j/P_j in [-1, 1], where
   prod_i (b_i z - z^-1/b_i) = sum_j C_j z^(2j-n),  prod_i (b_i z + z^-1/b_i) = sum_j P_j z^(2j-n),  b_i = exp(-d y_i/2).
Background: walls (m = 0, weight 1/2 each) at +-R.  The cluster is hidden by Lam_h at the floor: p_A(0) = exp(-Lam_h) p_walls(0).
With omega = p_A^2/p:   int N'^2/p, int f'^2, D = int omega (g' + g (s_A - theta s))^2 for theta = 0, 1/2, 1;  a = int omega g^2.
Everything is evaluated from the closed forms in the log domain (the sum over atoms would cancel catastrophically in double precision).

Limit R -> infinity (x = R y, zeros x_i = R y_i fixed, d fixed):  f ~ P(x) sech(x)^(1/2), L ~ R^2/2 and
   int f'^2/(aL) -> 2 int (P' - P tanh(x)/2)^2 sech / int P^2 sech;  the same with P' (int N'^2/p) and with P' - P tanh x (D).
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.special import logsumexp
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LPHI0 = -0.5 * math.log(2 * math.pi)


def lncosh(x):
    ax = np.abs(x); return ax + np.log1p(np.exp(-2 * ax)) - math.log(2)


def product_eval(R, zeros, d, Lam_h, ppu=None, half=None, c=0.0):
    """zeros: the y_i (near the floor y = 0).  c: the centre of the cluster (its atoms sit at c + x_j; c = -t puts it off-centre).  Returns L and the three ratios to a."""
    yi = np.asarray(zeros, float); n = len(yi)
    half = half or min(R + 12.0, max(40.0 / R * (1 + n / 4), 6 * (float(np.max(np.abs(yi))) if n else 0.0) + 40.0 / R))      # nu lives within a few x-units of the floor
    ppu = ppu or int(max((80 if n < 50 else 30) * R, 4000 / half)); y = np.linspace(-half, half, int(2 * half * ppu) + 1); dy = y[1] - y[0]; y = y + 0.381966 * dy          # the grid is shifted: W (g'/g)^2 has a removable singularity at a zero
    while n and np.min(np.abs(y[None, :] - yi[:, None])) < 1e-9 * dy: y = y + 0.0731 * dy
    a_i = d * (y[None, :] - yi[:, None]) / 2
    lpA0 = float(np.sum(lncosh(d * (0 - yi) / 2) + math.log(2))) if n else 0.0                                              # ln[prod 2cosh] at y = 0
    lkap = -Lam_h + (-R * R / 2) - lpA0 + c * c / 2                                                    # ln kappa: p_A(0) = exp(-Lam_h) p_walls(0)
    lpA = lkap + LPHI0 - (y - c) ** 2 / 2 + (np.sum(lncosh(a_i) + math.log(2), 0) if n else 0.0)
    lpw = LPHI0 - y * y / 2 - R * R / 2 + lncosh(R * y) + math.log(2) - math.log(2)                     # walls: phi(y) exp(-R^2/2) cosh(R y)
    lp = np.logaddexp(lpA, lpw); pi = np.exp(lpA - lp)
    T = np.tanh(a_i)
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        lg2 = 2 * np.sum(np.log(np.abs(T)), 0) if n else np.zeros_like(y)                                 # ln g^2 (g itself would underflow for large n)
        s2 = np.sinh(np.clip(2 * a_i, -700, 700)); s2 = np.where(s2 == 0, 1e-300, s2)
        qg = np.sum(d / s2, 0) if n else np.zeros_like(y)                                                 # g'/g = sum_i d/sinh(d (y - y_i))
    sA = -(y - c) + ((d / 2) * np.sum(T, 0) if n else 0.0); sw = -y + R * np.tanh(R * y); s = pi * sA + (1 - pi) * sw
    lom = 2 * lpA - lp + lg2; cmax = lom[np.isfinite(lom)].max(); W = np.where(np.isfinite(lom), np.exp(lom - cmax), 0.0) * dy          # W = omega g^2 dy (relative)
    ar = float(np.sum(W))
    # total mass of the state (walls 1 + cluster): the cluster mass is kappa * sum_j P_j exp(x_j^2/2); it is tiny when hidden, but it is put in
    P = np.array([1.0]); 
    for b in np.exp(-d * yi / 2): P = np.convolve(P, [1 / b, b])
    xj = (2 * np.arange(n + 1) - n) * d / 2; lmassA = lkap + logsumexp(np.log(P) + xj * c + xj * xj / 2)
    lZ = np.logaddexp(0.0, lmassA)
    L = -(cmax + math.log(ar)) + lZ                                                                      # a = int N^2/p with mu normalised
    I = lambda th: float(np.sum(np.where(W > 0, W * (qg + sA - th * s) ** 2, 0.0)) / ar)
    nu = W / ar
    return {'R': R, 'n': n, 'd': d, 'Lam_h': Lam_h, 'L': L, 'Fp_a': I(0.0), 'f2_a': I(0.5), 'D_a': I(1.0), 'Fp_over_L': I(0.0) / L, 'f2_over_ln2a': I(0.5) / (L + math.log(2)), 'D_over_L': I(1.0) / L,
            'E': I(1.0) - L, 'Ef': I(0.5) - L, 'c': c, 'lkap': float(lkap), 'cluster_mass_ln': float(lmassA), 'edge_nu': float(max(nu[0], nu[-1]) / nu.max()), 'half': half}


def product_atoms(zeros, d, c=0.0):
    """the atoms of the product cluster: positions c + x_j, ln of the weights divided by kappa, and marks m_j"""
    yi = np.asarray(zeros, float); n = len(yi); P = np.array([1.0]); Cc = np.array([1.0])
    for b in np.exp(-d * yi / 2): P = np.convolve(P, [1 / b, b]); Cc = np.convolve(Cc, [-1 / b, b])
    xj = (2 * np.arange(n + 1) - n) * d / 2
    return c + xj, np.log(P) + xj * c + xj * xj / 2, Cc / P


class Limit:
    """the limiting Rayleigh quotients on polynomials of degree <= n with the weight sech(x)"""
    def __init__(self, nmax=40, scale=None):
        self.x = np.linspace(-240, 240, 480001); dx = self.x[1] - self.x[0]; self.sw = np.sqrt(dx / np.cosh(np.clip(self.x, -700, 700))); self.th = np.tanh(self.x)
        self.scale = scale or 25.0; self.B = np.vander(self.x / self.scale, nmax + 1, increasing=True)
        self.dB = np.zeros_like(self.B); self.dB[:, 1:] = self.B[:, :-1] * np.arange(1, nmax + 1) / self.scale

    def top(self, n, theta):
        Q, Rm = np.linalg.qr(self.B[:, :n + 1] * self.sw[:, None]); Ri = np.linalg.inv(Rm)
        F = ((self.dB[:, :n + 1] - theta * self.th[:, None] * self.B[:, :n + 1]) * self.sw[:, None]) @ Ri
        w, v = np.linalg.eigh(F.T @ F); coef = Ri @ v[:, -1]                                            # coefficients in powers of x/scale
        roots = np.roots(coef[::-1]) * self.scale
        return 2 * float(w[-1]), roots

    def value(self, zeros_x, theta):
        P = np.prod(self.x[None, :] - np.asarray(zeros_x, float)[:, None], 0); dP = np.gradient(P, self.x)
        return 2 * float(np.sum((self.sw * (dP - theta * self.th * P)) ** 2) / np.sum((self.sw * P) ** 2))


class Limit2:
    """the same Rayleigh quotients for large n: orthonormal polynomials of the weight sech by the Stieltjes recurrence on a grid (with re-orthogonalisation);
    q_k = p_k sech^(1/2);  (p_k' - theta tanh p_k) sech^(1/2) = q_k' + (1/2 - theta) tanh q_k."""
    def __init__(self, nmax=120, half=1100.0, dx=0.02):
        x = np.arange(-half, half + dx / 2, dx); self.x = x; sw = np.sqrt(dx / np.cosh(np.clip(x, -700, 700)))
        Q = np.zeros((len(x), nmax + 1)); Q[:, 0] = sw / np.linalg.norm(sw)
        for k in range(nmax):
            v = x * Q[:, k]
            for _ in range(2): v -= Q[:, :k + 1] @ (Q[:, :k + 1].T @ v)
            Q[:, k + 1] = v / np.linalg.norm(v)
        self.Q = Q; self.dQ = np.gradient(Q, dx, axis=0); self.th = np.tanh(x); self.G = {}

    def top(self, n, theta):
        if theta not in self.G:
            F = self.dQ + (0.5 - theta) * self.th[:, None] * self.Q; self.G[theta] = F.T @ F
        w, v = np.linalg.eigh(self.G[theta][:n + 1, :n + 1]); f = self.Q[:, :n + 1] @ v[:, -1]
        big = np.abs(f) > 1e-9 * np.max(np.abs(f)); idx = np.where(big)[0]; sg = np.sign(f[idx]); ch = np.where(sg[1:] * sg[:-1] < 0)[0]
        roots = [self.x[idx[i]] - f[idx[i]] * (self.x[idx[i + 1]] - self.x[idx[i]]) / (f[idx[i + 1]] - f[idx[i]]) for i in ch]
        return 2 * float(w[-1]), np.array(roots)
