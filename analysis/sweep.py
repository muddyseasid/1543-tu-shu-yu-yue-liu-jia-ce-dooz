"""Sweep voucher counterfactuals for each fit-window right-censored ticket.

A voucher scenario flips one censored ticket to observed with an evidenced
pickup time T (total shelf hours, T > censor). We sweep T over the feasible
range and refit only the KM curves under the frozen feature state / frozen
calibration. We record every live ticket whose estimate crosses a decision
boundary and every disposition change.
"""
import sys
from dataclasses import replace

sys.path.insert(0, '/workspace/src')
sys.path.insert(0, '/workspace/analysis')

from trial_harness import base_pipeline, trial_run, disposition_map
from shelfhold.release_review import service as dispatch_svc

CAPACITY, MODE = 12, 'balanced'
CROWDED_LINE, TRIGGER_LINE = 30.0, 34.0


def live_estimates(checked):
    return {a.raw.key: round(a.estimate, 4) for a in checked}


def crossed(before, after):
    moves = []
    for key in sorted(before):
        b, a = before[key], after[key]
        if b == a:
            continue
        lines = []
        for line, name in ((TRIGGER_LINE, '阈值34'), (CROWDED_LINE, '拥挤30')):
            if (b - line) * (a - line) < 0:
                lines.append(f'{name}{"↓" if a < line else "↑"}')
        moves.append((key, b, a, round(a - b, 3), ','.join(lines) or '区间内'))
    return moves


def main():
    base = base_pipeline()
    train = list(base['windows'].train)
    censored = [r for r in train if not r.observed]
    base_plan = dispatch_svc.plan_jobs(base['checked_live'], base['drift'].domain, CAPACITY, MODE)
    base_disp = disposition_map(base_plan)
    base_est = live_estimates(base['checked_live'])

    summary = []
    for rec in censored:
        flag = int(rec.weekday >= 4)
        best = {'flips': -1, 'detail': None, 'T': None, 'moves': None}
        any_effect = False
        for T in range(int(rec.outcome) + 1, 97):
            modified = replace(rec, observed=True, outcome=float(T))
            records = tuple(modified if r.key == rec.key else r for r in train)
            trial = trial_run(base, records, CAPACITY, MODE)
            est = live_estimates(trial['checked_live'])
            moves = crossed(base_est, est)
            disp = disposition_map(trial['allocation'])
            flips = sorted(k for k in disp if disp[k][:2] != base_disp[k][:2])
            if moves:
                any_effect = True
            if len(flips) > best['flips']:
                best = {'flips': len(flips), 'detail': flips, 'T': T,
                        'moves': moves, 'balance': trial['allocation'].balance}
        affected_curves = sorted({int(a.raw.input_values[2] >= 4) for a in base['checked_live']})
        summary.append((rec.key, rec.cohort, flag, rec.held_age, rec.outcome,
                        rec.notice_lag, rec.renewals, rec.waiting_readers,
                        any_effect, best))

    print(f'{"ticket":10} {"zone":6} curve anchor cens  clue(lag/ren/wait)  effect  bestFlips@T  flipped-dispositions')
    for key, zone, flag, anchor, cens, lag, ren, wait, effect, best in summary:
        clue = f'{lag:g}/{ren:g}/{wait:g}'
        print(f'{key:10} {zone:6} {flag:5d} {anchor:6g} {cens:5g} {clue:>16}  {str(effect):6s} '
              f'{best["flips"]:6d}@{best["T"]}  {best["detail"]}')

    print('\n--- estimate move detail at each ticket\'s strongest T ---')
    for key, zone, flag, anchor, cens, lag, ren, wait, effect, best in summary:
        if not effect:
            continue
        print(f'\n{key} (curve weekend={flag}, anchor={anchor}, censor={cens}) best T={best["T"]}, balance={best["balance"]}')
        for mv in best['moves']:
            print('   ', mv, 'base_disp=', base_disp[mv[0]][:2])


if __name__ == '__main__':
    main()
