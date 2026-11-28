"""Fast joint voucher trials using precomputed frozen training vectors.

Frozen features mean every fit-window record always maps to the same
FeatureVector; a voucher only toggles (outcome, observed) on the KM inputs.
So we precompute vectors once and swap KM inputs directly, bypassing repeated
feature transforms and drift recomputation (which is identical under the
freeze and already known from the baseline).
"""
import sys
from dataclasses import replace
from itertools import combinations

sys.path.insert(0, '/workspace/src')
sys.path.insert(0, '/workspace/analysis')

from trial_harness import base_pipeline, disposition_map
from shelfhold.shelf_survival import service as model_svc
from shelfhold.tail_replay import service as calibration_svc
from shelfhold.release_review import service as dispatch_svc

CAPACITY, MODE = 12, 'balanced'
LINES = (34.0, 30.0)


def fast_trial(base, flips):
    """flips: {key: new total pickup hour T}; refit KM only."""
    state = base['state']
    train_vectors = []
    for v in base['features'].train:
        if v.key in flips:
            train_vectors.append(replace(v, outcome=float(flips[v.key]), observed=True))
        else:
            train_vectors.append(v)
    kernel = model_svc.fit_model(tuple(train_vectors), state.fingerprint)
    scored = model_svc.predict(kernel, base['features'].live, state.fingerprint)
    checked = calibration_svc.validate_predictions(scored, base['calibration'])
    allocation = dispatch_svc.plan_jobs(checked, base['drift'].domain, CAPACITY, MODE)
    return checked, allocation


def est_map(checked):
    return {a.raw.key: a.estimate for a in checked}


def main():
    base = base_pipeline()
    cens = [v for v in base['features'].train if not v.observed]
    by_curve = {0: [v for v in cens if int(v.input_values[2] >= 4) == 0],
                1: [v for v in cens if int(v.input_values[2] >= 4) == 1]}
    base_plan = dispatch_svc.plan_jobs(base['checked_live'], base['drift'].domain, CAPACITY, MODE)
    base_disp = disposition_map(base_plan)
    base_est = est_map(base['checked_live'])
    earliest = {v.key: int(v.outcome) + 1 for v in cens}

    def report(name, flips):
        checked, alloc = fast_trial(base, flips)
        disp = disposition_map(alloc)
        print(f'\n=== {name}: {len(flips)} receipts, balance {alloc.balance} (base 4) ===')
        for k in sorted(base_est):
            b, a = base_est[k], est_map(checked)[k]
            tags = []
            for line in LINES:
                if (b - line) * (a - line) < 0:
                    tags.append(f'cross{line:g}{"down" if a < line else "up"}')
            if tags or abs(a - b) > 1e-9:
                print(f'  {k:10} {b:7.3f}->{a:7.3f} ({a-b:+.3f}) {",".join(tags):24} '
                      f'{base_disp[k][:2]} -> {disp[k][:2]}')
        flips_disp = [k for k in disp if disp[k][:2] != base_disp[k][:2]]
        print('  DISPOSITION FLIPS:', flips_disp or 'none')
        return checked, disp

    report('A ALL 16 receipts @ censor+1', earliest)
    report('B workday curve 12 @ censor+1', {v.key: int(v.outcome) + 1 for v in by_curve[0]})
    report('C weekend curve 4 @ censor+1', {v.key: int(v.outcome) + 1 for v in by_curve[1]})
    report('D all 16 receipts late @90', {v.key: 90 for v in cens})

    print('\n=== E: minimal earliest-T receipt sets causing any disposition flip ===')
    keys = [v.key for v in cens]
    hit = []
    for size in range(1, len(keys) + 1):
        for combo in combinations(keys, size):
            _, alloc = fast_trial(base, {k: earliest[k] for k in combo})
            disp = disposition_map(alloc)
            changed = [k for k in disp if disp[k][:2] != base_disp[k][:2]]
            if changed:
                hit.append((combo, changed, alloc.balance))
        if hit:
            print(f'first flips appear at receipt-set size {size}, {len(hit)} combos')
            for combo, changed, bal in hit[:15]:
                curves = sorted({int(next(v for v in cens if v.key == k).input_values[2] >= 4) for k in combo})
                print(' ', combo, 'curves', curves, '->', changed, 'balance', bal)
            break
    else:
        print('no combination of receipts flips any disposition')


if __name__ == '__main__':
    main()
