"""End-to-end allocation under evidenced single-clue interventions.

Runs the full plan_jobs allocation (capacity 12, balance 4 at baseline) for
each intervention that changes a ticket's recommended state, so we see which
ones become real dispatch/releases rather than recommendation-only changes.
All scenarios reuse frozen features, frozen model and frozen calibration;
intervention estimates never overwrite the base ticket.
"""
import sys
from dataclasses import replace

sys.path.insert(0, '/workspace/src')
sys.path.insert(0, '/workspace/analysis')

from trial_harness import base_pipeline, disposition_map
from shelfhold.release_review import service as dispatch_svc
from shelfhold.release_review.contracts import Policy
from shelfhold.shelf_survival import service as model_svc
from shelfhold.tail_replay import service as cal_svc
from shelfhold.pickup_context import service as feat_svc
from shelfhold.pickup_context.contracts import RAW_KEYS

CAP, MODE = 12, 'balanced'


def main():
    base = base_pipeline()
    state, kernel = base['state'], base['kernel']
    attention = set(base['drift'].domain)

    def assess(vector):
        return cal_svc.check_point(model_svc.predict_one(kernel, vector), base['calibration'])
    def est_num(vector):
        return assess(vector).estimate

    live = list(base['features'].live)
    base_plan = dispatch_svc.plan_jobs(base['checked_live'], base['drift'].domain, CAP, MODE)
    base_disp = disposition_map(base_plan)
    base_assigned = {k for k, v in base_disp.items() if v[0] == '已分派'}

    scenarios = []
    for v in live:
        for alt in feat_svc.render_interventions(v, state, est_num):
            pos = RAW_KEYS.index(alt['变更项'])
            modified = tuple(alt['置换值'] if pos == i else x for i, x in enumerate(v.input_values))
            vals, factors, flags = feat_svc.numeric_fields(modified, state)
            v2 = replace(v, values=vals, factors=factors, input_values=modified, excursions=flags)
            policy = Policy.select(CAP, MODE)
            old_rec = dispatch_svc.recommend(assess(v), attention, policy)
            new_rec = dispatch_svc.recommend(assess(v2), attention, policy)
            if (new_rec.state, new_rec.reason) != (old_rec.state, old_rec.reason):
                scenarios.append((v.key, alt['情形'], alt['变更项'], alt['原值'], alt['置换值'], v2,
                                  (old_rec.state, old_rec.reason), (new_rec.state, new_rec.reason)))

    print(f'baseline assigned {len(base_assigned)}: {sorted(base_assigned)}; balance {base_plan.balance}\n')
    print(f'{"ticket":10} {"intervention":24} {"recommend change":28} {"newly dispatched?":16} effect')
    actionable = []
    for key, name, field, oldv, newv, v2, old, new in scenarios:
        # Full allocation with only this vector swapped.
        swapped = tuple(v2 if x.key == key else x for x in live)
        scored = model_svc.predict(kernel, swapped, state.fingerprint)
        checked = cal_svc.validate_predictions(scored, base['calibration'])
        plan = dispatch_svc.plan_jobs(checked, base['drift'].domain, CAP, MODE)
        disp = disposition_map(plan)
        newly = sorted(({k for k, val in disp.items() if val[0] == '已分派'}) - base_assigned)
        dropped = sorted(base_assigned - {k for k, val in disp.items() if val[0] == '已分派'})
        effect = []
        if newly: effect.append(f'新增派单 {newly}')
        if dropped: effect.append(f'退出派单 {dropped}')
        if not effect: effect.append('仅候选/标记变化，工位不变')
        tag = 'YES' if newly else '.'
        print(f'{key:10} {name:24} {str(old)+"->"+str(new):28} {tag:16} {"; ".join(effect)} (balance {plan.balance})')
        if newly:
            actionable.append((key, name, newly, plan.balance))

    print('\nactionable (produces a new dispatch within spare capacity):')
    for a in actionable:
        print(' ', a)


if __name__ == '__main__':
    main()
