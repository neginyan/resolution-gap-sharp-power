"""Paper L (from lab stage EU): an independent two-dimensional evaluator for states made of point masses, rho = sum_j w_j delta_{x_j} (x_j in (v, w) coordinates).
The posterior is the discrete distribution r_j(y) on the atoms, so every quantity is a closed form:
  st = (m - y)/sigma,  Cov(Z|Y) = Cov(X|Y)/sigma^2,  D_pp = Var(Z_p|Y) - 1 + st_p^2/2,  W_zz = Var(Z_z|Y) + st_z^2 - 1,
  gap (paper K, Proposition A3):  sigma J g = 2A + N,  N = E[st_p (E[f0(X_z)|Y] - f0(Y_z))]/sigma,  f0(x) = x - sin x.
The integral over y is a trapezoid sum on a grid of spacing sigma/h_res covering the atoms +- 9 sigma.  It uses no other code of this repository.
In the records, 'X' is the main term Gamma = 2 A_w^0 + N_phi^0 of the paper; 'ET_W' is Lemma 10 (second derivative along the position)."""
import os, sys, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar

RES = os.path.join(os.path.dirname(HERE), 'lab', 'results'); R2 = math.sqrt(2)


def evaluate(X, lw, sig, h_res=10.0, rows=4000):
    X = np.asarray(X, float); lw = np.asarray(lw, float); lw = lw - logsumexp(lw)
    lo = X.min(0) - 9 * sig; hi = X.max(0) + 9 * sig; dy = sig / h_res
    gv = np.arange(lo[0], hi[0] + dy, dy); gw = np.arange(lo[1], hi[1] + dy, dy)
    xz = (X[:, 0] + X[:, 1]) / R2; xp = (X[:, 0] - X[:, 1]) / R2
    keys = ['m', 'A', 'B', 'cos_p2', 'sin_D_w', 'sin2_D2', 'S_p', 'M_s', 'p2', 'phi0_p2', 'A0w', 'N0', 'Nphi', 'v2z2', 'v4', 'Wzz2', 'Iz', 'Nterm', 'E2', 'svw']
    acc = dict.fromkeys(keys, 0.0)
    for i0 in range(0, len(gv), max(1, rows // len(gw) + 1)):
        V, Wg = np.meshgrid(gv[i0:i0 + max(1, rows // len(gw) + 1)], gw, indexing='ij'); yv = V.ravel(); yw = Wg.ravel()
        d2 = (yv[:, None] - X[None, :, 0]) ** 2 + (yw[:, None] - X[None, :, 1]) ** 2
        la = lw[None, :] - d2 / (2 * sig * sig) - math.log(2 * math.pi * sig * sig); lp = logsumexp(la, axis=1); r = np.exp(la - lp[:, None]); pw = np.exp(lp) * dy * dy
        mv = r @ X[:, 0]; mw = r @ X[:, 1]; stv = (mv - yv) / sig; stw = (mw - yw) / sig
        mz = r @ xz; mp = r @ xp; yz = (yv + yw) / R2; stz = (stv + stw) / R2; stp = (stv - stw) / R2
        Vzz = (r @ xz ** 2 - mz ** 2) / sig ** 2; Vpp = (r @ xp ** 2 - mp ** 2) / sig ** 2
        Dpp = Vpp - 1 + 0.5 * stp ** 2; Wzz = Vzz + stz ** 2 - 1
        phi0 = 1 - np.cos(yz); phim = 1 - np.cos(mz); sy = np.sin(yz); cy = np.cos(yz)
        Ef0 = r @ (xz - np.sin(xz)); f0y = yz - np.sin(yz)
        vals = {'m': np.ones_like(yv), 'A': stw ** 2, 'B': stv ** 2, 'cos_p2': cy * stp ** 2, 'sin_D_w': sy * Dpp * stw, 'sin2_D2': sy ** 2 * Dpp ** 2, 'S_p': sy ** 2 * stp ** 2, 'M_s': sy ** 2,
                'p2': stp ** 2, 'phi0_p2': phi0 * stp ** 2, 'A0w': stw ** 2 * (1 - phi0 / 4), 'N0': 0.5 * stv ** 2 * phi0, 'Nphi': 0.5 * stv ** 2 * phim, 'v2z2': stv ** 2 * stz ** 2, 'v4': stv ** 4,
                'Wzz2': Wzz ** 2, 'Iz': stz ** 2, 'Nterm': stp * (Ef0 - f0y) / sig, 'E2': 0.5 * sig * stp * sy * Wzz, 'svw': stv * stw}
        for k in keys: acc[k] += float(np.sum(pw * vals[k]))
    M0 = acc.pop('m'); q = {k: v / M0 for k, v in acc.items()}; q['mass'] = M0; q['sigma'] = sig
    A, B = q['A'], q['B']; J = A + B; q['J'] = J; q['X'] = 2 * q['A0w'] + q['N0']; q['M'] = A + q['Nphi']; q['g'] = (2 * A + q['Nterm']) / (sig * J)
    q['Rprime'] = sig * J * q['g'] - q['X'] - q['E2']; q['n_grid'] = len(gv) * len(gw)
    return q


def lam_best(Ms, Sp):
    return minimize_scalar(lambda t: math.log(Ms / (t * Sp)) / (1 - t), bounds=(1e-9, 1 - 1e-9), method='bounded').fun


def steps(q):
    s = q['sigma']; A, B, X, M, N = q['A'], q['B'], q['X'], q['M'], q['Nphi']; L = lam_best(q['M_s'], q['S_p']); Lz = lam_best(1.0, q['Iz'])
    Lb = 2 * math.log(1 / s) + math.log(2 * (math.pi ** 2 + s * s)); Lam = (Lb + math.log(20)) / 0.9; cX = 0.1362948
    b = B / X
    return {'I_T': abs(s * q['cos_p2'] - 2 * R2 * q['sin_D_w']) / (s * q['p2']), 'a_T': s * s * q['cos_p2'] ** 2 / (8 * A * q['sin2_D2']), 'a_T_wrong4': s * s * q['cos_p2'] ** 2 / (4 * A * q['sin2_D2']),
            'b_T': q['sin2_D2'] / (q['S_p'] * L), 'E1': q['S_p'] / (4 * q['N0'] + A), 'E2_': A * q['S_p'] / (4 * X * X / 3), 'E3': q['phi0_p2'] / (2 * X), 'AplusN0_le_X': (A + q['N0']) / X,
            'cos_lower_margin': ((q['cos_p2'] - X * (0.5 * (math.sqrt(b) - 1) ** 2 - 2)) / X) if b > 1 else float('nan'),
            'N0_le': q['N0'] / (N + math.sqrt(3) * s * math.sqrt(N) + 0.75 * s * s), 'N0_le_wrong_no_sqrt': q['N0'] / (N + 0.75 * s * s),
            'X_le': X / (2 * M + math.sqrt(3) * s * math.sqrt(M) + 0.75 * s * s), 'v2z2': q['v2z2'], 'v4': q['v4'],
            'ET_W': q['Wzz2'] / (q['Iz'] * (Lz + 1)), 'ET_W_wrong_no_plus1': q['Wzz2'] / (q['Iz'] * Lz),
            'Rprime_bound': abs(q['Rprime']) / (0.6455 * s * s * math.sqrt(q['J'])), 'E2_bound': abs(q['E2']) / (0.5 * s * math.sqrt(q['S_p']) * math.sqrt(q['Wzz2'])),
            'final_X': X / (s * q['J']) / (cX / math.sqrt(Lam)), 'inO': M < 112 * s * s, 'Iz_le_J': q['Iz'] / q['J']}


def states(rng):
    out = []
    for sig in (0.5, 0.2, 0.1, 0.05):
        for k in range(6):
            n = int(rng.integers(2, 9)); sc = float(np.exp(rng.uniform(math.log(0.3), math.log(3)))) * sig * 4
            X = rng.normal(0, 1, (n, 2)) * sc; lw = rng.uniform(-2, 0, n); out.append(('random %d atoms, scale %.2g' % (n, sc), X, lw, sig))
        # a comb in v (alternating rows of atoms), a two-well state (z = 0 and z = pi), a tilted line of atoms
        xs = np.arange(-3, 4) * 1.3 * sig; out.append(('row of 7 atoms along v (spacing 1.3 sigma)', np.stack([xs, 0 * xs], 1), np.zeros(7), sig))
        out.append(('row of 7 atoms along w', np.stack([0 * xs, xs], 1), np.zeros(7), sig))
        zp = math.pi / R2; out.append(('two wells z = 0 and z = pi (pairs along v)', np.array([[-sig, 0], [sig, 0], [zp - sig, zp], [zp + sig, zp]]), np.zeros(4), sig))
        out.append(('line of atoms along z (tilted 45 deg)', np.stack([xs / R2, xs / R2], 1), np.zeros(7), sig))
    return out


def main():
    rng = np.random.default_rng(1127); rows = []; t0 = time.time()
    for name, X, lw, sig in states(rng):
        q = evaluate(X, lw, sig); st = steps(q); st.update({'state': name, 'sigma': sig, 'g': q['g'], 'J': q['J'], 'X': q['X'], 'M': q['M'], 'mass': q['mass'], 'raw': q})
        rows.append(st)
        print('%-44s s=%.2f J=%.3f X=%.3f g=%7.3f | I_T %.0e a_T %.3f b_T %.3f E1 %.3f E2 %.3f E3 %.3f | N0 %.3f X %.3f | v2z2 %.2f v4 %.2f | W %.3f | R\' %.3f E2b %.3f | fin %.1f' % (
            name[:44], sig, q['J'], q['X'], q['g'], st['I_T'], st['a_T'], st['b_T'], st['E1'], st['E2_'], st['E3'], st['N0_le'], st['X_le'], st['v2z2'], st['v4'], st['ET_W'], st['Rprime_bound'], st['E2_bound'], st['final_X']), flush=True)
    json.dump(rows, open(os.path.join(RES, 'eu_brute2d.json'), 'w'), indent=1, default=float); print('%.0fs' % (time.time() - t0))


if __name__ == '__main__': main()
