"""Paper L -- every explicit constant of the proof, in outward-rounded interval arithmetic (src/iv.py: decimal, 60 digits).
Each claim is (description, enclosure of the exact expression, the value used in the text, side): side 'le' means the exact value is at most the
printed one (the upper end of the enclosure must not exceed it), 'ge' at least, 'eq' exactly, 'true' a condition.  Writes results/l_constants.json.
    python src/l_constants.py"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fractions import Fraction as Fr
from decimal import Decimal as Dc
from iv import Iv, PI, E, sqrt, ln

OUT = os.path.join(os.path.dirname(HERE), 'results', 'l_constants.json')
C = []


def claim(sect, desc, val, printed, side):
    if side == 'true': ok = bool(val); enc = None
    else:
        v = Iv.c(val); p = Dc(printed); enc = (str(v.lo), str(v.hi))
        ok = {'le': v.hi <= p, 'ge': v.lo >= p, 'eq': v.lo == p == v.hi, 'lt': v.hi < p, 'gt': v.lo > p}[side]
    C.append({'section': sect, 'claim': desc, 'enclosure': enc, 'printed': printed, 'side': side, 'ok': bool(ok)})
    return val


def main():
    s3 = sqrt(3); I = lambda x: Iv(Fr(x))
    # ---------------- Lemma 7 (threshold): the numerator constants ----------------
    c1 = s3 / 2 + s3 + sqrt(960) / 6; claim('numerator', 'c1 = sqrt3/2 + sqrt3 + sqrt960/6', c1, '7.77', 'le')
    xpm = 2 * sqrt(2) + sqrt(I(Fr(3, 2)))
    c2 = xpm / sqrt(2); claim('numerator', 'c2 = (2 sqrt2 + sqrt(3/2))/sqrt2', c2, '2.87', 'le')
    c3 = xpm / 2; claim('numerator', 'c3 = (2 sqrt2 + sqrt(3/2))/2', c3, '2.03', 'le')
    c4 = sqrt(I(Fr(203, 100)) ** 2 + 2 * I(Fr(287, 100)) ** 2); claim('threshold', 'c4 = sqrt(2.03^2 + 2 * 2.87^2)', c4, '4.5382', 'le')
    q = I(56) - I(Fr(45382, 10000)) * sqrt(112) - I(Fr(777, 100)); claim('threshold', '112/2 - 4.5382 sqrt112 - 7.77 (> 0)', q, '0.2022', 'ge')
    claim('threshold', 'x = sqrt112 >= c4 (the quadratic increases from there)', sqrt(112), '4.5382', 'ge')
    claim('expansion', 'sqrt15/6', sqrt(15) / 6, '0.6455', 'le')
    # ---------------- Theorem 12 (main term) ----------------
    lam = (1 - 1 / sqrt(400)) ** 2 / 2 - I(Fr(2, 400)); claim('main term', 'lambda_400 = (1 - 1/20)^2/2 - 2/400', lam, '0.44625', 'eq')
    cX = lam / ((1 + I(Fr(1, 400))) * sqrt(I(Fr(32, 3)))); claim('main term', 'c_X = lambda_400/((1 + 1/400) sqrt(32/3))', cX, '0.13629', 'ge')
    tau = I(Fr(1, 10)); thr = 1 / (E * tau); claim('main term', '1/(e tau), tau = 0.1 (case 2 threshold for S*)', thr, '3.678', 'ge')
    claim('main term', 'case 2: Gamma > 1/(4 e tau) and Gamma/(sigma J) > 1/(8 e tau sigma); 1/(8 e tau)', 1 / (8 * E * tau), '0.4598', 'ge')
    s = I(Fr(1, 100)); Lb = 2 * ln(1 / s) + ln(2 * (PI ** 2 + s * s)); Lam = (Lb + ln(I(20))) / I(Fr(9, 10))
    claim('main term', 'case 1 at sigma = 1e-2: 1/(401 sigma) - c_X/sqrt(Lambda) > 0', 1 / (401 * s) - cX / sqrt(Lam), '0', 'gt')
    claim('main term', 'Lambda at sigma = 1e-2', Lam, '16.88', 'le')
    claim('main term', 'case 1: 1/(401 sigma) at sigma = 1e-2', 1 / (401 * s), '0.2493', 'ge')
    claim('main term', 'Lambda >= (ln(2 pi^2) + ln 20)/0.9 >= 1 for sigma <= 1 (so c_X/sqrt(Lambda) <= c_X < 0.2493)', (ln(2 * PI ** 2) + ln(I(20))) / I(Fr(9, 10)), '1', 'ge')
    # ---------------- Section V (outside O) ----------------
    kout = 2 + s3 / sqrt(112) + I(Fr(3, 448)); claim('outside', 'k_out = 2 + sqrt3/sqrt112 + 3/448', kout, '2.17036', 'le')
    claim('outside', '2 k_out', 2 * kout, '4.34072', 'le')
    # ---------------- Theorem 1 constants ----------------
    cg = cX / (2 * kout); claim('theorem 1', 'c_X/(2 k_out)', cg, '0.031399', 'ge')
    Cp = (ln(2 * (PI ** 2 + s * s)) + ln(I(20))) / 2; claim('theorem 1', "C' = (ln(2(pi^2 + 1e-4)) + ln 20)/2", Cp, '2.990', 'le')
    cp = cX / (2 * kout) * sqrt(I(Fr(9, 20))); claim('theorem 1', "c' = c_X/(2 k_out) sqrt(0.9/2)", cp, '0.02106', 'ge')
    claim('theorem 1', 'inside O: (3/4) c_X', I(Fr(3, 4)) * cX, '0.1022', 'ge')
    claim('theorem 1', 'inside O, in the form of Theorem 1: 0.1022 sqrt(0.45) > c\'', I(Fr(1022, 10000)) * sqrt(I(Fr(45, 100))), '0.068', 'ge')
    # ---------------- Section VI (inside O) ----------------
    CX = 224 + sqrt(336) + I(Fr(3, 4)); claim('inside', 'C_X = 224 + sqrt(336) + 3/4', CX, '243.081', 'le')
    Eph = 2 * (112 + sqrt(336) + I(Fr(3, 4))); claim('inside', 'E[phi0 st_p^2] coefficient 2(112 + sqrt336 + 3/4)', Eph, '262.161', 'le')
    claim('inside', 'twice that', 2 * Eph, '524.322', 'le')
    # P* = max_{0<=a<=112} a (451 - 3a + 4 sqrt(3 (112 - a))): concave; the tangent at a0 lies above it
    a0 = Fr(7505578314361382, 10 ** 14)
    A0 = I(a0); m = 3 * (112 - A0); fA = A0 * (451 - 3 * A0 + 4 * sqrt(m)); fp = 451 - 6 * A0 + 4 * sqrt(m) - 6 * A0 / sqrt(m)
    claim('inside', "|f'(a0)| (the tangent point is a near-maximizer)", abs_iv(fp), '1e-12', 'le')
    up = fA + abs_iv(fp) * 112; claim('inside', 'P* <= f(a0) + |f\'(a0)| 112 (tangent of the concave f at a0 = 75.0558)', up, '20110.71', 'le')
    claim('inside', 'f\'\' < 0 on [0,112): -6 - 12/sqrt(3(112-a)) - 9a/(3(112-a))^(3/2) < 0 (every term negative)', True, '', 'true')
    claim('inside', 'S_max(a) = 451 - 3a + 4 sqrt(3(112 - a)) decreases; S_max(112) = 115', I(451 - 336), '115', 'eq')
    claim('inside', '(451 + 4 sqrt336) 1e-4 (the largest S_p at sigma = 1e-2)', (451 + 4 * sqrt(336)) * I(Fr(1, 10000)), '0.053', 'le')
    claim('inside', 'leading coefficient of B_max: 2 sqrt(8 P*), P* = 20110.71 (printed as about 802)', 2 * sqrt(8 * I(Fr(2011071, 100))), '802.3', 'le')
    claim('inside', 'S_max <= 451 + 4 sqrt336 (for the monotonicity of S ln(1/(tau S)) at sigma <= 1e-2): (451 + 4 sqrt336) 1e-4 < 1/e', (451 + 4 * sqrt(336)) * I(Fr(1, 10000)) < 1 / E, '', 'true')

    def Bmax(sig, t):
        l = ln(1 / sig); RO = sqrt(8 * I(Fr(2011071, 100)) * (2 * l - ln(115 * t)) / (1 - t))
        return (sqrt(112) * sig + sqrt(2 * sig * RO + I(Fr(524322, 1000)) * sig * sig)) ** 2
    sig0 = I(Fr(23, 10 ** 9)); tB = I(Fr(1, 40)); J = 112 * sig0 ** 2 + Bmax(sig0, tB)
    claim('inside', 'J_max(2.3e-8), tau_B = 0.025 (P* = 20110.71, 524.322)', J, '1.0916e-4', 'le')
    claim('inside', 'J_max(2.3e-8) <= J0 = 1.1e-4', J, '0.00011', 'le')
    for sg, val in ((Fr(1, 10 ** 6), '1140'), (Fr(1, 10 ** 12), '1140')):
        sgi = I(sg); claim('inside', 'B_max/(sigma sqrt l) at sigma = %s (compared with the records)' % ('1e-6' if sg == Fr(1, 10 ** 6) else '1e-12'), Bmax(sgi, tB) / (sgi * sqrt(ln(1 / sgi))), val, 'le')
    claim('inside', 'monotonicity of J_max: 2 l - ln(115 tau_B) > 1 at sigma = 2.3e-8', 2 * ln(1 / sig0) - ln(115 * tB), '1', 'gt')
    # Theorem 19 (small information), J0 = 1.1e-4, tau_W = 1/13
    J0 = I(Fr(11, 100000)); tW = I(Fr(1, 13))
    s2 = 2 * PI ** 2 * J0 / (1 - 2 * J0); claim('inside', 'sigma^2 <= 2 pi^2 J0/(1 - 2 J0)', s2, '2.1718e-3', 'le')
    al = 1 / (2 * (PI ** 2 + I(Fr(21718, 10 ** 7)))); claim('inside', 'alpha >= 1/(2(pi^2 + 2.1718e-3))', al, '0.050649', 'ge')
    Xi2 = J0 * (ln(1 / (tW * J0)) / (1 - tW) + 1); claim('inside', 'Xi^2 <= J0 (ln(1/(tau_W J0))/(1 - tau_W) + 1)', Xi2, '1.50187e-3', 'le')
    claim('inside', 'monotonicity of x (ln(1/(tau x))/(1 - tau) + 1) on (0, J0]: J0 < exp(-tau_W)/tau_W', (-tW).exp() / tW - J0, '0', 'gt')
    Xi = sqrt(I(Fr(150187, 10 ** 8))); claim('inside', 'Xi <= sqrt(1.50187e-3)', Xi, '0.038754', 'le')
    ALm = I(Fr(50649, 10 ** 6))
    t1 = I(Fr(150187, 10 ** 8)) / ALm; claim('inside', 'Xi^2/alpha', t1, '0.029653', 'le')
    t2 = I(Fr(38754, 10 ** 6)) / (2 * sqrt(ALm)); claim('inside', 'Xi/(2 sqrt alpha)', t2, '0.086100', 'le')
    t3 = I(Fr(6455, 10000)) * sqrt(J0) / ALm; claim('inside', '0.6455 sqrt(J0)/alpha', t3, '0.133667', 'le')
    tot = I(Fr(29653, 10 ** 6)) + I(Fr(86100, 10 ** 6)) + I(Fr(133667, 10 ** 6)); claim('inside', 'bracket = sum of the three printed terms', tot, '0.249420', 'le')
    claim('inside', 'bracket <= 1/4', tot, '0.25', 'le')
    claim('inside', 'margin of the bracket: 1/4 - 0.249420', I(Fr(1, 4)) - tot, '0.000580', 'ge')
    s2x = 2 * PI ** 2 * J0 / (1 - 2 * J0); alx = 1 / (2 * (PI ** 2 + s2x)); brx = Xi2 / alx + sqrt(Xi2) / (2 * sqrt(alx)) + I(Fr(6455, 10000)) * sqrt(J0) / alx
    claim('inside', 'the bracket without rounding the inputs (for comparison)', brx, '0.249417', 'le')
    claim('inside', 'its margin 1/4 - bracket (unrounded inputs)', I(Fr(1, 4)) - brx, '0.000583', 'ge')
    # the variant with the threshold J0 = 1.9e-8 of the earlier proof (reported, not used in the paper): sigma = 3.2e-12, tau_B = 0.02
    sK = I(Fr(32, 10 ** 13)); JK = 112 * sK ** 2 + Bmax(sK, I(Fr(1, 50))); claim('variant', 'J_max(3.2e-12), tau_B = 0.02 (variant, J0 = 1.9e-8)', JK, '1.8718e-8', 'le')
    # ---------------- comparisons printed in the text ----------------
    for sg, val in ((Fr(1, 10 ** 15), '3.43e-3'),):
        b = I(Fr(2106, 10 ** 5)) / sqrt(ln(1 / I(sg)) + I(Fr(2990, 1000))); claim('comparison', "c'/sqrt(l + C') at sigma = 1e-15", b, val, 'ge')
    b24 = I(Fr(2106, 10 ** 5)) / sqrt(ln(I(10 ** 24)) + I(Fr(2990, 1000))); claim('comparison', "c'/sqrt(l + C') at sigma = 1e-24", b24, '2.760e-3', 'le')
    claim('comparison', "the comb of Ref. F at 1e-24: g = 0.168869 over c'/sqrt(l + C')", I(Fr(168869, 10 ** 6)) / b24, '61.1', 'ge')
    # K's bound at 1e-15 (quoted from Ref. K): 3/4 alpha/(alpha sigma + 1268 kbar), kbar = sqrt(psi(Lbar))
    sg = I(Fr(1, 10 ** 15)); alK = 1 / (2 * (PI ** 2 + sg * sg)); LbK = 2 * ln(1 / sg) + ln(1 / alK)
    psi = 289 * LbK ** 2 * sqrt(LbK) / (ln(2 * LbK) * sqrt(ln(2 * LbK))) + 4 * LbK + I(Fr(357, 100)); kb = sqrt(psi)
    bK = I(Fr(3, 4)) * alK / (alK * sg + 1268 * kb); claim('comparison', "Ref. K's bound at sigma = 1e-15", bK, '2.8e-8', 'le')
    ok = all(c['ok'] for c in C)
    json.dump({'ok': ok, 'n': len(C), 'claims': C}, open(OUT, 'w'), indent=1)
    for c in C: print('%-4s %-5s %-90s %s' % (c['section'], 'ok' if c['ok'] else 'FAIL', c['claim'][:90], c['printed']))
    print('%d claims, all hold: %s' % (len(C), ok))
    return ok


def abs_iv(x):
    if x.lo >= 0: return x
    if x.hi <= 0: return -x
    return Iv(Dc(0), max(-x.lo, x.hi))


if __name__ == '__main__': sys.exit(0 if main() else 1)
