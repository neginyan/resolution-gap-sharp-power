"""Stage EU: a few of stage ET's stored rows recomputed with stage ET's own code (er_def + et_core) and compared with the record."""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
RES = os.path.join(os.path.dirname(HERE), 'results'); ETR = RES
import er_engine as E, er_def, et_core as C, es_ibp as I
I.RES = RES


def main():
    out = []
    stored = {r['state']: r for f in ('et_states_V.json', 'et_states_R.json') for r in json.load(open(os.path.join(ETR, f)))}
    T, Tb, vn, wn = E.valley(1e-12, R=3.0, Lam_h=-2.0, w0=2.0, ellc=1.0, zeros=(-0.35, 0.35)); r1 = C.measure('V valley n=2 w0=2 sigma=1e-12', 1e-12, er_def.gap_def(T, 1e-12, vn, wn))
    st = json.load(open(os.path.join(RES, 'er_base_state_1e-06.json'))); st['settings'] = dict(nv=192, n0=11, nper=12, coarse=100); r2 = C.measure('R paper F comb 1e-6', 1e-6, I.defg(st))
    for r in (r1, r2):
        s = stored[r['state']]; d = {k: abs(r[k] - s[k]) / max(abs(s[k]), 1e-300) for k in ('a_T', 'b_T', 'X', 'g', 'final_g', 'W_lemma', 'core') if k in s and k in r}
        out.append({'state': r['state'], 'rel_diff_to_record': d}); print(r['state'], {k: '%.1e' % v for k, v in d.items()})
    json.dump(out, open(os.path.join(RES, 'eu_recompute_et.json'), 'w'), indent=1)


if __name__ == '__main__': main()
