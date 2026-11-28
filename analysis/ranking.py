"""Policy robustness, minimal-set thresholds, marginal influence and overlap."""
import sys
from dataclasses import replace
from itertools import combinations

sys.path.insert(0, '/workspace/src')
sys.path.insert(0, '/workspace/analysis')

from trial_harness import base_pipeline, disposition_map
from shelfhold.shelf_survival import service as model_svc
from shelfhold.tail_replay import service as calibration_svc
from shelfhold.release_review import service as dispatch_svc


def fast_trial(base, flips, capacity, mode):
    state = base['state']
    vectors = tuple(replace(v, outcome=float(flips[v.key]), observed=True) if v.key in flips else v
                    for v in base['features'].train)
    kernel = model_svc.fit_model(vectors, state.fingerprint)
    scored = model_svc.predict(kernel, base['features'].live, state.fingerprint)
    checked = calibration_svc.validate_predictions(scored, base['calibration'])
    alloc = dispatch_svc.plan_jobs(checked, base['drift'].domain, capacity, mode)
    return checked, alloc


def est_of(checked):
    return {a.raw.key: a.estimate for a in checked}


def main():
    base = base_pipeline()
    cens = [v for v in base['features'].train if not v.observed]
    earliest = {v.key: int(v.outcome) + 1 for v in cens}
    late = {v.key: 90 for v in cens}
    base_disp = disposition_map(dispatch_svc.plan_jobs(base['checked_live'], base['drift'].domain, 12, 'balanced'))

    print('--- 1) robustness across capacity / strategy (state+reason flips vs baseline 12/balanced) ---')
    for cap, mode in ((8, 'balanced'), (12, 'focus'), (60, 'focus'), (1, 'balanced')):
        for name, flips in (('early16', earliest), ('late16', late)):
            _, alloc = fast_trial(base, flips, cap, mode)
            disp = disposition_map(alloc)
            ref_plan = dispatch_svc.plan_jobs(base['checked_live'], base['drift'].domain, cap, mode)
            ref = disposition_map(ref_plan)
            changed = [k for k in disp if disp[k][:2] != ref[k][:2]]
            states = {k: (ref[k][0], disp[k][0]) for k in changed if ref[k][0] != disp[k][0]}
            print(f' cap={cap:2d} {mode:8s} {name:8s} code-flips={len(changed)} state-flips={states} balance={alloc.balance}')

    print('\n--- 2) minimal LATE-T receipt sets (workday curve only) for NOTICE_LATE->CROWDED reason flip ---')
    wd = [v for v in cens if int(v.input_values[2] >= 4) == 0]
    target5 = ['RS-1253', 'RS-1254', 'RS-1256', 'RS-1262', 'RS-RECHECK']
    keys = [v.key for v in wd]
    latemap = {v.key: 90 for v in wd}
    first_size = None
    for size in range(1, len(keys) + 1):
        hits = []
        for combo in combinations(keys, size):
            _, alloc = fast_trial(base, {k: latemap[k] for k in combo}, 12, 'balanced')
            disp = disposition_map(alloc)
            flipped = [k for k in target5 if disp[k][1] == 'CROWDED_SHELF']
            if flipped:
                hits.append((combo, flipped))
        if hits:
            first_size = size
            print(f' first reason flip at {size} receipts; {len(hits)} combos; example: {hits[0][0]} -> {hits[0][1]}')
            break
    # how many of the 5 flip as the whole workday set grows in a fixed ordering
    print(' cumulative coverage with all 12 workday late receipts:', end=' ')
    _, alloc = fast_trial(base, latemap, 12, 'balanced')
    disp = disposition_map(alloc)
    print([k for k in target5 if disp[k][1] == 'CROWDED_SHELF'])

    print('\n--- 3) per-voucher marginal influence (single early receipt) ---')
    base_est = est_of(base['checked_live'])
    rows = []
    for v in cens:
        checked, _ = fast_trial(base, {v.key: int(v.outcome) + 1}, 12, 'balanced')
        d = est_of(checked)
        moved = sum(1 for k in d if abs(d[k] - base_est[k]) > 1e-9)
        maxdrop = min(d[k] - base_est[k] for k in d)
        rows.append((v.key, int(v.input_values[2] >= 4), v.input_values[5], v.outcome, moved, round(maxdrop, 3)))
    for r in sorted(rows, key=lambda x: (x[1], x[5])):
        print(f' {r[0]:9} curve={r[1]} anchor={r[2]:g} censor={r[3]:g} moves={r[4]:2d} live tickets, max drop {r[5]:+.3f}h')

    print('\n--- 4) live clusters each curve feeds (batch overlap) ---')
    from collections import defaultdict
    feed = defaultdict(list)
    for a in base['checked_live']:
        feed[int(a.raw.input_values[2] >= 4)].append((a.raw.key, a.raw.input_values[5], base_disp[a.raw.key][0]))
    for flag, items in sorted(feed.items()):
        print(f' curve weekend={flag}: {len(items)} live tickets -> {items}')

    print('\n--- 5) determinism / no double occupancy ---')
    c1, a1 = fast_trial(base, earliest, 12, 'balanced')
    c2, a2 = fast_trial(base, dict(reversed(list(earliest.items()))), 12, 'balanced')
    print(' rerun identical dispositions:', disposition_map(a1) == disposition_map(a2),
              '| unique jobs:', len({j.key for j in a1.jobs}) == len(a1.jobs),
              '| used+balance==cap:', sum(j.cost for j in a1.jobs if j.state == '已分派') + a1.balance == a1.capacity)


if __name__ == '__main__':
    main()
