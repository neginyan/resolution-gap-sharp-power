"""Stage ER §4: the candidate two-dimensional quantity on every recorded state.
    k_AM^2 := sigma^2 (A + B)^2/(4 A theta B) = sigma^2/(4 theta alpha (1 - alpha)),  alpha = A/(A + B)
(1/k_AM is the geometric mean of the two branch terms 2A/(sigma(A+B)) and theta B/(2 sigma (A+B)) times 2, so g_branch >= 1/k_AM.)
Sources: the records of stages EE and EH (paper K's repository copy, K_REPO), of stages EB/EC (their zips, EC_ZIPS), paper F's 13 case-3 states (inside EE's
ee_fc_F13.json) and this stage's rows (results/er_*.json).  Writes results/er_records.json (a compact table: one line per source + the extreme states)."""
import os, sys, json, glob, math, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(os.path.dirname(HERE), 'results')
KREPO = os.environ.get('K_REPO', '../resolution-gap-every-state'); ECZ = os.environ.get('EC_ZIPS', 'out_EC')


SEEN = set()


def walk(o, fn, src):
    if isinstance(o, dict):
        if 'g' in o and 'sigma' in o and ('theta' in o or 'Q' in o) and ('A_frac' in o or 'A' in o or 'A_over_2sigma' in o): fn(o, src)
        else:
            for v in o.values(): walk(v, fn, src)
    elif isinstance(o, list):
        for v in o: walk(v, fn, src)


def rec(o, src, rows):
    try:
        sig = float(o['sigma']); g = float(o['g'])
        al = float(o['A_frac']) if 'A_frac' in o else (o['A'] / (o['A'] + o['B']) if 'A' in o else 2 * sig * float(o['A_over_2sigma']))
        if 'branch_ap' in o: th = 2 * sig * o['branch_ap'] / (1 - al)                                           # theta without rounding (as ee_engine.finish)
        elif 'theta_direct' in o or 'theta' in o: th = float(o.get('theta_direct', o.get('theta')))
        else: th = float(o['Q']) * float(o['W2']) / 4
        key = (sig, g, o.get('k_eff2'))
        if key in SEEN: return
        SEEN.add(key)
        if not (sig > 0 and g > 0 and th > 0 and 0 < al < 1 and math.isfinite(g)): return
        l = math.log(1 / sig); k2 = sig * sig / (4 * th * al * (1 - al))
        r = {'src': src, 'sigma': sig, 'l': l, 'g': g, 'g_sqrt_l': g * math.sqrt(l), 'theta': th, 'alpha': al, 'kAM2': k2, 'kAM2_over_l': k2 / l, 'g_kAM': g * math.sqrt(k2),
             'k_eff2': o.get('k_eff2'), 'Q': o.get('Q'), 'case3_op': o.get('case3_op', o.get('case3')), 'case3_text': o.get('case3_text'), 'label': o.get('label', o.get('tag', ''))}
        if o.get('C_w') and o.get('k_eff2'): r['H'] = 4 * o['k_eff2'] / (o['C_w'] ** 2 * k2)
        if o.get('Q') and (o.get('B') or (o.get('T1') or {}).get('B')): B = o.get('B') or o['T1']['B']; r['Q_kAM2_over_B'] = o['Q'] * k2 / B; r['B'] = B
        rows.append(r)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return


def collect():
    rows = []; f_ = lambda o, s: rec(o, s, rows)
    for f in sorted(glob.glob(os.path.join(KREPO, 'results_E[EH]', '*.json'))):
        if 'plant' in f: continue
        walk(json.load(open(f, encoding='utf-8')), f_, 'paperK-repo/' + os.path.basename(os.path.dirname(f)) + '/' + os.path.basename(f))
    for zf in sorted(glob.glob(os.path.join(ECZ, '*stageEC*.zip'))):
        z = zipfile.ZipFile(zf)
        for n in z.namelist():
            if n.endswith('.json') and 'plant' not in n: walk(json.loads(z.read(n)), f_, os.path.basename(zf) + ':' + n.split('/')[-2] + '/' + n.split('/')[-1])
    for f in sorted(glob.glob(os.path.join(RES, 'er_tolls2d.json')) + glob.glob(os.path.join(RES, 'er_comb*.json')) + glob.glob(os.path.join(RES, 'er_overlay*.json'))):
        walk(json.load(open(f, encoding='utf-8')), f_, 'ER/' + os.path.basename(f))
    return rows


def main():
    rows = collect(); groups = {}
    for r in rows: groups.setdefault(r['src'].split('/')[0].split(':')[0] + '/' + (r['src'].split('/')[-2] if '/' in r['src'] else ''), []).append(r)
    def stat(R):
        c3 = [r for r in R if r['case3_op']]; H = [r['H'] for r in R if 'H' in r]; QB = [r['Q_kAM2_over_B'] for r in R if 'Q_kAM2_over_B' in r]
        top = max(R, key=lambda r: r['kAM2_over_l']); low = min(R, key=lambda r: r['g_sqrt_l'])
        return {'n': len(R), 'n_case3_op': len(c3), 'max_kAM2_over_l': top['kAM2_over_l'], 'max_kAM2_minus_l': max(r['kAM2'] - r['l'] for r in R), 'argmax': {k: top[k] for k in ('src', 'label', 'sigma', 'g_sqrt_l', 'kAM2', 'k_eff2')},
                'min_g_kAM': min(r['g_kAM'] for r in R), 'max_g_kAM': max(r['g_kAM'] for r in R), 'median_g_kAM': sorted(r['g_kAM'] for r in R)[len(R) // 2],
                'min_g_sqrt_l': low['g_sqrt_l'], 'kAM2_over_l_at_min_g_sqrt_l': low['kAM2_over_l'],
                'max_keff2_over_kAM2': max((r['k_eff2'] / r['kAM2'] for r in R if r['k_eff2']), default=None), 'min_keff2_over_kAM2': min((r['k_eff2'] / r['kAM2'] for r in R if r['k_eff2']), default=None),
                'max_keff2_over_l': max((r['k_eff2'] / r['l'] for r in R if r['k_eff2']), default=None),
                'H_min': min(H) if H else None, 'H_max': max(H) if H else None, 'max_Q_kAM2_over_B': max(QB) if QB else None, 'n_with_Q_and_B': len(QB)}
    out = {'definition': 'kAM2 = sigma^2/(4 theta alpha (1 - alpha)), alpha = A/(A + B)', 'all': stat(rows), 'by_source': {k: stat(v) for k, v in sorted(groups.items())},
           'n_violating_kAM2_le_l': sum(1 for r in rows if r['kAM2'] > r['l']), 'n_violating_kAM2_le_l_plus_1': sum(1 for r in rows if r['kAM2'] > r['l'] + 1),
           'top10_kAM2_over_l': [{k: r.get(k) for k in ('src', 'label', 'sigma', 'g', 'g_sqrt_l', 'kAM2', 'kAM2_over_l', 'k_eff2', 'g_kAM', 'case3_op')} for r in sorted(rows, key=lambda r: -r['kAM2_over_l'])[:10]],
           'lowest10_g_kAM': [{k: r.get(k) for k in ('src', 'label', 'sigma', 'g', 'g_sqrt_l', 'kAM2', 'g_kAM', 'case3_op')} for r in sorted(rows, key=lambda r: r['g_kAM'])[:10]]}
    json.dump(out, open(os.path.join(RES, 'er_records.json'), 'w'), indent=1, default=float)
    a = out['all']; print('records: %d states (%d case 3 op).  max k_AM^2/l = %.4f, max (k_AM^2 - l) = %.3f; g k_AM in [%.4f, %.3g] (median %.3f); k_eff^2/k_AM^2 in [%.3g, %.3g]; violations of k_AM^2 <= l: %d' % (
        a['n'], a['n_case3_op'], a['max_kAM2_over_l'], a['max_kAM2_minus_l'], a['min_g_kAM'], a['max_g_kAM'], a['median_g_kAM'], a['min_keff2_over_kAM2'], a['max_keff2_over_kAM2'], out['n_violating_kAM2_le_l']))
    for k, v in out['by_source'].items(): print('  %-45s n %4d  max k_AM^2/l %.4f  min g k_AM %.4f  min g sqrt(l) %.4f  H in [%s, %s]' % (k, v['n'], v['max_kAM2_over_l'], v['min_g_kAM'], v['min_g_sqrt_l'], v['H_min'], v['H_max']))
    print('top:', out['top10_kAM2_over_l'][0]); print('lowest g k_AM:', out['lowest10_g_kAM'][:3])


if __name__ == '__main__': main()
