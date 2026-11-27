# lab/ — the working code behind the records

This folder keeps the code and the stored records of the two lab stages behind the paper, unchanged except for default paths:

- `src/et_*.py`, `src/er_*.py`, `src/es_*.py` and the older modules they import: the code that evaluates every quantity of the paper from its definition on 334 two-dimensional states (stage ET), and the one-dimensional check of the log-convexity on 260 measures. In these records the key `X` is the main term Γ = 2A_w⁰ + N_φ⁰ of the paper, `W_lemma` is Lemma 10, and `final_X`, `final_g` are the ratios to the bounds of Theorem 11 and Theorem 1.
- `src/eu_*.py`: the independent point-mass evaluator, the two-code comparison and the one-dimensional check on 120 Gaussian mixtures (stage EU).
- `results/`: the stored records read by `src/l_records.py` and `verification/quick.py`.

Re-running the stage-ET code needs the published repository of Paper F (v1.5.0; pass its location with `F_REPO`) and, for the recorded periodic window states, the repository of Paper K (`K_REPO`). The verification of this repository does not need them: it reads the stored records and recomputes the independent checks with `src/l_points.py` and `src/l_lnw.py`.
