"""Paper L -- the numbers printed in the text (paper/sections/*.tex, without the generated table and the references), checked.
Every number in the text (decimals, powers of ten, and integers >= 10 outside \\frac) must be in the inventory below, and every entry of
the inventory must occur in the text.  Each entry is one of
  'computed'  : compared with the interval arithmetic (results/l_constants.json) or the stored records (results/l_records.json),
                with the direction of rounding stated ('up': printed >= exact, 'down': printed <= exact, 'round': correctly rounded,
                'enclosed': the exact value lies in the printed interval);
  'parameter' : a choice made in the proof (thresholds, tau, K, ...) or a fixed quantity (E Z^6 = 15, ...), found in the code where it is used;
  'quoted'    : a number of another paper (the range of Ref. K) or of the setting (model versions, digits).
    python verification/text_numbers.py        (writes results/l_text_numbers.json)"""
import os, re, sys, json, glob, math
from decimal import Decimal as D
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SEC = os.path.join(ROOT, 'paper', 'sections'); RES = os.path.join(ROOT, 'results')
SKIP = ('D_table.tex', '11_references.tex')


def tokens():
    out = {}
    for f in sorted(glob.glob(os.path.join(SEC, '*.tex'))):
        if os.path.basename(f) in SKIP: continue
        s = open(f).read()
        s = re.sub(r'\\(label|ref|eqref|cite|input|url|section|subsection)\{[^}]*\}', '', s)
        s = re.sub(r'\\(t?frac)(\d)(\d)', ' ', s); s = re.sub(r'\\(t?frac)\{(\d+)\}\{(\d+)\}', r' \2 \3 ', s); s = re.sub(r'\\(t?frac)(\d)\{', '{', s); s = re.sub(r'\\(t?frac)\{(\d+)\}(\d)', r' \2 ', s)
        s = re.sub(r'[A-Za-z]_\{?\d+\}?', ' ', s)                         # subscripts such as v_1, lambda_{400} are names
        s = re.sub(r'(?<!TEN)\^\{?\d+\}?(?![\d.])', ' ', s.replace('10^', 'TEN^'))  # exponents of variables
        s = s.replace('TEN^', '10^')
        for m in re.finditer(r'(\d+(?:\.\d+)?)\\times10\^\{?(-?\d+)\}?|10\^\{?(-?\d+)\}?|(\d+(?:\.\d+)?)', s):
            if m.group(1): t = '%se%s' % (m.group(1), m.group(2))
            elif m.group(3): t = '1e%s' % m.group(3)
            else:
                t = m.group(4)
                if '.' not in t and int(t) < 10: continue
            out.setdefault(t, set()).add(os.path.basename(f))
    return out


def unit(p):
    m, _, e = p.partition('e'); dec = len(m.split('.')[1]) if '.' in m else 0
    return D(1).scaleb(-dec + (int(e) if e else 0))


def val(p): return D(p.replace('e', 'E'))


def cmp(p, v, how):
    v = D(str(v)); P = val(p); u = unit(p)
    if how == 'up': return P >= v and P - v < u
    if how == 'down': return P <= v and v - P < u
    if how == 'round': return abs(P - v) <= u / 2 * (1 + D('1e-9'))
    if how == 'le': return P >= v
    if how == 'ge': return P <= v
    raise ValueError(how)


def main(verbose=True):
    C = json.load(open(os.path.join(RES, 'l_constants.json')))['claims']; R = json.load(open(os.path.join(RES, 'l_records.json')))
    def cl(sub, end=1):
        c = [c for c in C if sub in c['claim']]; assert len(c) >= 1, sub; return D(c[0]['enclosure'][end])
    code = ''.join(open(f).read() for f in glob.glob(os.path.join(ROOT, 'src', '*.py')))
    comp = lambda p, v, how: ('computed', p, v, how)
    INV = [
        # Theorem 1 and its constants
        comp('0.02106', cl("c' = c_X/(2 k_out)", 0), 'down'), comp('0.021063', cl("c' = c_X/(2 k_out)", 0), 'down'), comp('2.990', cl("C' = (ln", 1), 'up'),
        comp('0.1022', cl('inside O: (3/4) c_X', 0), 'down'), comp('0.068', cl('0.1022 sqrt(0.45)', 0), 'down'),
        comp('0.13629', cl('c_X = lambda_400', 0), 'down'), comp('0.44625', cl('lambda_400 =', 0), 'round'), comp('0.2493', cl('case 1: 1/(401 sigma)', 0), 'down'), comp('0.4598', cl('1/(8 e tau)', 0), 'down'),
        comp('2.17036', cl('k_out = 2', 1), 'up'), comp('0.031399', cl('c_X/(2 k_out)', 0), 'down'), comp('0.6455', cl('sqrt15/6', 1), 'up'),
        comp('7.77', cl('c1 =', 1), 'up'), comp('2.87', cl('c2 =', 1), 'up'), comp('2.03', cl('c3 =', 1), 'up'), comp('4.5382', cl('c4 =', 1), 'up'), comp('0.2022', cl('112/2 - 4.5382', 0), 'down'),
        # inside O
        comp('243.081', cl('C_X = 224', 1), 'up'), comp('262.161', cl('2(112 + sqrt336', 1), 'up'), comp('524.322', cl('twice that', 1), 'up'), comp('20110.71', cl('P* <= f(a0)', 1), 'up'),
        comp('0.053', cl('(451 + 4 sqrt336) 1e-4 (the', 1), 'up'), comp('802', cl('leading coefficient of B_max', 1), 'round'), comp('75.06', D('75.05578314361382'), 'round'),
        comp('1.1e3', cl('B_max/(sigma sqrt l) at sigma = 1e-12', 1), 'round'),
        comp('2.1718e-3', cl('sigma^2 <= 2 pi^2', 1), 'up'), comp('0.050649', cl('alpha >= 1/(2(pi^2', 0), 'down'), comp('1.50187e-3', cl('Xi^2 <= J0', 1), 'up'), comp('0.038754', cl('Xi <= sqrt', 1), 'up'),
        comp('0.029653', cl('Xi^2/alpha', 1), 'up'), comp('0.086100', cl('Xi/(2 sqrt alpha)', 1), 'up'), comp('0.133667', cl('0.6455 sqrt(J0)/alpha', 1), 'up'), comp('0.249420', cl('bracket = sum', 1), 'up'),
        comp('0.000580', cl('margin of the bracket', 0), 'down'), comp('0.249416', cl('without rounding', 1), 'round'), comp('0.000584', cl('its margin 1/4 - bracket', 0), 'round'),
        comp('1.0916e-4', cl('J_max(2.3e-8), tau_B', 1), 'up'), comp('1.09153', cl('J_max(2.3e-8), tau_B', 0) * 10000, 'down'), comp('1.09154', cl('J_max(2.3e-8), tau_B', 1) * 10000, 'up'),
        comp('34.1', cl('monotonicity of J_max', 0), 'round'),
        # comparisons
        comp('3.4e-3', cl("at sigma = 1e-15", 0), 'round'), comp('2.8e-8', cl("Ref. K's bound", 1), 'round'), comp('2.76e-3', cl('at sigma = 1e-24', 1), 'round'),
        comp('61.2', D(str(R['min_final_g']['value'])), 'round'), comp('61', D(str(R['min_final_g']['value'])), 'down'), comp('0.1689', D(str(R['comb_1e-24']['g'])), 'round'),
        # records (Sec. VIII)
        comp('334', R['n_states'], 'round'), comp('36', R['excluded']['n'], 'round'), comp('31', R['excluded']['per_family']['E'], 'round'), comp('298', R['n_used'], 'round'),
        comp('217', R['per_family']['E'], 'round'), comp('80', R['per_family']['O'], 'round'), comp('19', R['per_family']['V'], 'round'), comp('9.4e-3', R['max_I_T_defect_used'], 'round'), comp('77', R['n_I_T_below_1e-6'], 'round'),
        comp('2.8e-2', R['sigma_range'][1], 'up'), comp('0.967', R['max_a_T']['value'], 'round'), comp('0.906', R['a_T_comb_1e-24'], 'round'), comp('88', R['power_a_T_wrong4']['n_above_1'], 'round'),
        comp('1.935', R['power_a_T_wrong4']['max'], 'round'), comp('0.422', R['max_b_T']['value'], 'round'), comp('0.096', R['max_core']['value'], 'up'), comp('0.500', R['max_Sp_le_4N0_plus_A']['value'], 'up'),
        comp('0.187', R['max_ASp_le_4X2_3']['value'], 'round'), comp('1.54', R['min_cos_margin']['value'], 'down'), comp('5.3e-3', -R['E2R_over_Gamma_all']['min'], 'up'), comp('1.4e-2', R['E2R_over_Gamma_all']['max'], 'up'), comp('14.1', R['min_final_X']['value'], 'down'), comp('3.0000', R['max_v4']['value'], 'round'),
        comp('1.500', R['max_v2z2']['value'], 'round'), comp('0.99999', R['max_X_le']['value'], 'round'), comp('1.99998', R['power_X_over_M']['max'], 'round'), comp('292', R['power_X_over_M']['n_above_1'], 'round'),
        comp('271', R['outside_O']['n'], 'round'), comp('1.89', R['outside_O']['min_g_over_halfM_bound'], 'down'), comp('27', R['inside_O']['n'], 'round'), comp('116.4', R['inside_O']['max_Gamma_over_sigma2'], 'up'),
        comp('9.84', R['inside_O']['max_B_over_sigma_sqrt_l'], 'up'), comp('5.3e-3', R['inside_O']['max_abs_E2R_over_Gamma'], 'up'), comp('1.4e-2', R['E2R_over_Gamma_all']['max'], 'round'),
        comp('0.274', R['max_W_lemma']['value'], 'round'), comp('74.9', R['min_final_g']['next'][1][0], 'round'), comp('89.1', R['min_final_g']['next'][2][0], 'round'),
        comp('198', R['final_g_V_range'][0], 'round'), comp('3.0e4', R['final_g_V_range'][1], 'round'), comp('40', R['points']['n'], 'round'), comp('8.3e-14', R['points']['max_I_T'], 'round'),
        comp('0.170', R['points']['max']['a_T'], 'up'), comp('0.750', R['points']['max']['b_T'], 'up'), comp('14', R['two_codes']['n'], 'round'), comp('1.1e-14', R['two_codes']['worst_except_symmetric_zero'], 'up'),
        comp('120', R['lnw_mixtures']['n'], 'round'), comp('5.9e-13', max(R['lnw_mixtures']['P%d' % i] for i in range(1, 7)), 'round'), comp('6e-7', R['lnw_mixtures']['rel_Iprime'], 'round'),
        comp('3.6e-5', R['lnw_mixtures']['rel_Isecond'], 'round'), comp('1.1e-13', R['lnw_mixtures']['rel_W2'], 'round'), comp('1.0000', R['lnw_mixtures']['max_slice_W_ratio'], 'round'),
        comp('260', R['lnw_measures']['n'], 'round'), comp('9.1e-5', R['lnw_measures']['min_t2_lnJ_second'], 'round'), comp('20', R['lnw_measures']['per_kind']['adversarial'], 'round'),
        comp('112', R['max_W_lemma']['n'], 'round'), comp('1e-36', R['sigma_range'][0], 'round'), comp('0.5', max(R['points']['sigmas']), 'round'), comp('0.05', min(R['points']['sigmas']), 'round'),
    ]
    PAR = {  # parameters of the proof and fixed quantities, with a string that must occur in src/ (where the parameter is used)
        '112': '112', '400': '400', '401': '401', '0.1': 'Fr(1, 10)', '0.9': 'Fr(9, 10)', '0.45': 'Fr(45, 100)', '20': 'I(20)', '0.025': 'Fr(1, 40)', '13': 'Fr(1, 13)', '1.1e-4': 'Fr(11, 100000)',
        '2.3e-8': 'Fr(23, 10 ** 9)', '1e-2': 'Fr(1, 100)', '1e-4': '1e-4', '448': '448', '224': '224', '336': '336', '451': '451', '115': '115', '960': 'sqrt(960)', '32': 'Fr(32, 3)', '15': 'sqrt(15)',
        '75.05578314361382': '7505578314361382', '60': '60 digits', '45': '45', '30': '30', '1e-15': '10 ** 15', '1e-24': '10 ** 24', '1e-6': '10 ** 6', '1e-12': '10 ** 12', '1e-8': 'Fr(19', '10': '10',
        '1e-16': None, '1e-17': None, '16': None, '17': None, '24': None, '36': None, '1e-3': None, '1e-10': None, '1e-9': None, '1e-5': None,
        '1e-14': None, '1e-13': None, '1e-7': None, '1e-21': None, '12': None, '0.2': None, '1e-1': None}
    QUOTED = {'1.5e-14': "the range of Ref. K's main theorem", '5.5': 'model version (acknowledgments)', '5.2': 'model version (acknowledgments)', '1.0': 'Version 1.0', '1e-14': "order of the two-code agreement"}
    toks = tokens(); problems = []; rows = []
    inv = {}
    for k, p, v, how in INV: inv.setdefault(p, []).append((v, how))
    for t, files in sorted(toks.items()):
        if t in inv:
            for v, how in inv[t]:
                ok = cmp(t, v, how); rows.append({'number': t, 'kind': 'computed', 'value': str(v)[:20], 'rounding': how, 'ok': ok, 'files': sorted(files)})
                if not ok: problems.append(('computed', t, str(v)[:20], how))
        elif t in PAR:
            needle = PAR[t]; ok = needle is None or needle in code
            rows.append({'number': t, 'kind': 'parameter', 'ok': ok, 'files': sorted(files)})
            if not ok: problems.append(('parameter not found in src', t, needle))
        elif t in QUOTED: rows.append({'number': t, 'kind': 'quoted', 'note': QUOTED[t], 'ok': True, 'files': sorted(files)})
        else: problems.append(('not in the inventory', t, sorted(files)))
    for p in inv:
        if p not in toks: problems.append(('inventory entry not in the text', p))
    # deliberately wrong versions must be rejected
    wrong = [cmp('0.02107', cl("c' = c_X/(2 k_out)", 0), 'down'), cmp('2.989', cl("C' = (ln", 1), 'up'), cmp('243.080', cl('C_X = 224', 1), 'up'), cmp('0.249419', cl('bracket = sum', 1), 'up'),
             cmp('0.13630', cl('c_X = lambda_400', 0), 'down'), cmp('20110.70', cl('P* <= f(a0)', 1), 'up'), cmp('61.3', D(str(R['min_final_g']['value'])), 'round')]
    if any(wrong): problems.append(('a deliberately wrong number was accepted', wrong))
    out = {'ok': not problems, 'n_tokens': len(toks), 'n_computed': sum(1 for r in rows if r['kind'] == 'computed'), 'problems': problems, 'rows': rows}
    json.dump(out, open(os.path.join(RES, 'l_text_numbers.json'), 'w'), indent=1, default=str)
    if verbose:
        for p in problems: print('PROBLEM', p)
        print('%d numbers in the text, %d computed checks, %d wrong versions rejected; ok: %s' % (len(toks), out['n_computed'], len(wrong), out['ok']))
    return out


if __name__ == '__main__': sys.exit(0 if main()['ok'] else 1)
