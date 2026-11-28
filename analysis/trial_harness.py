"""Trial harness for voucher-driven KM retraining counterfactuals.

Isolated analysis script (run with `python3 -I`). Design constraints:

* Feature freeze (imputation medians, scales, training envelope) is fitted once
  on the original fit window and reused for every trial and every partition.
* A trial only rebuilds the Kaplan-Meier survival curves from a modified fit
  partition (the voucher hypothesis). Raw measurements of a ticket are not
  rewritten without an evidenced voucher scenario.
* Calibration residual bounds are fitted once on the untouched calibration
  window with the frozen model. Trial labels never enter calibration, replay
  or live partitions, so no trial label can leak into the calibration sample.
* The production pipeline and the fixture data are never mutated.
"""
import sys
from dataclasses import replace

sys.path.insert(0, '/workspace/src')

from shelfhold.pipeline import open_fixture
from shelfhold.hold_slips import service as intake_svc
from shelfhold.patron_cutoffs import service as window_svc
from shelfhold.patron_cutoffs import contracts as window_contract
from shelfhold.pickup_context import service as feature_svc
from shelfhold.shelf_survival import service as model_svc
from shelfhold.tail_replay import service as calibration_svc
from shelfhold.reading_mix import service as monitor_svc
from shelfhold.release_review import service as dispatch_svc


def base_pipeline(as_of=None):
    doc = open_fixture()
    as_of = doc['as_of'] if as_of is None else as_of
    intake = intake_svc.load_samples(iter(doc['records']), as_of)
    timeline = replace(window_contract.WindowRule.standard(allow_censor=True), as_of=as_of)
    windows = window_svc.build_windows(intake.entries, timeline)
    window_svc.model_inputs(windows)
    # Feature freeze: computed once from the pristine fit window.
    frozen_state = feature_svc.fit_features(windows.train)
    features = feature_svc.transform_windows(windows, frozen_state)
    kernel = model_svc.fit_model(features.train, frozen_state.fingerprint)
    evaluator = lambda part: model_svc.predict(kernel, part, frozen_state.fingerprint)
    # Calibration bounds frozen from the untouched calibration window.
    calibration = calibration_svc.prepare_verification(evaluator(features.calibration))
    grader = lambda forum: calibration_svc.validate_predictions(forum, calibration)
    replay_checked = grader(evaluator(features.replay))
    scored = evaluator(features.live)
    baseline = monitor_svc.fit_baseline(features.train, frozen_state.fingerprint)
    drift = monitor_svc.scan_current(baseline, features.live, frozen_state.fingerprint)
    checked_live = grader(scored)
    return {
        'doc': doc, 'intake': intake, 'windows': windows,
        'state': frozen_state, 'features': features, 'kernel': kernel,
        'calibration': calibration, 'evaluator': evaluator, 'grader': grader,
        'baseline': baseline, 'drift': drift,
        'checked_live': checked_live, 'replay_checked': replay_checked,
    }


def trial_run(base, modified_train_records, capacity=12, mode='balanced'):
    """Rebuild KM curves on modified fit records under the frozen feature state.

    `modified_train_records` are ShelfholdRecord objects (same intake/window
    assignment); features for every partition are recomputed with the frozen
    state, only the survival model is refit. Calibration bounds stay frozen.
    """
    state = base['state']
    train_vectors = feature_svc.transform_all(modified_train_records, state)
    kernel = model_svc.fit_model(train_vectors, state.fingerprint)
    evaluator = lambda part: model_svc.predict(kernel, part, state.fingerprint)
    grader = lambda forum: calibration_svc.validate_predictions(forum, base['calibration'])
    scored = evaluator(base['features'].live)
    baseline = monitor_svc.fit_baseline(train_vectors, state.fingerprint)
    drift = monitor_svc.scan_current(baseline, base['features'].live, state.fingerprint)
    checked_live = grader(scored)
    allocation = dispatch_svc.plan_jobs(checked_live, drift.domain, capacity, mode)
    return {
        'kernel': kernel, 'checked_live': checked_live, 'drift': drift,
        'allocation': allocation,
    }


def disposition_map(allocation):
    return {job.key: (job.state, job.reason, round(job.estimate, 4), job.cost, tuple(job.rule_hits))
            for job in allocation.jobs}


if __name__ == '__main__':
    base = base_pipeline()
    plan0 = dispatch_svc.plan_jobs(base['checked_live'], base['drift'].domain, 12, 'balanced')
    print('baseline balance', plan0.balance)
    for k, v in sorted(disposition_map(plan0).items()):
        print(' ', k, v)
