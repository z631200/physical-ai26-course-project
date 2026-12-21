"""P2-1 offline validation of cup_export_rule.py (handoff §3.2, step 1). No simulator.

usage (workspace root): python3 -I offline-checks/test_export_rule.py
  1. Regression: replays every saved V7 diagnostic (diagnostics/*.jsonl, sm v7) and requires the strict decision to
     equal what the recorder actually did (saved_this) for every attempt recorded before P2; for P2 recordings both
     recomputed decisions must equal the stored ones and saved_this the applied one.
     (recorded_saved in the table = the recorder's strict decision.)
  2. V7.8-C2 (diagnostics/v78_seed505.jsonl): strict rejects all three, act keeps all three, and the only waived
     reasons are the phase 1/5 hand overshoots.
  3. Edge cases built from a V7.8-C2 attempt: mixed reference + hand overshoot, missing or inconsistent monitor
     data, unknown reasons and each explicit ACT condition must reject.
Writes experiment_records/p2_export_check.json with the per-attempt replay table.
"""
import copy
import glob
import json
import os
import sys
import unittest

WS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, WS)
import cup_export_rule as rule  # noqa: E402

V78 = os.path.join(WS, 'diagnostics', 'v78_seed505.jsonl')


def load(path):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    head = rows[0] if rows and rows[0].get('type') == 'header' else {}
    return head, [r for r in rows if r.get('type') == 'attempt']


def eval_ok(head, rec):
    return bool(rec.get('sm_success')) and (head.get('save_rule') == 'sm' or bool(rec.get('eval_success')))


def v7_runs():
    out = []
    for path in sorted(glob.glob(os.path.join(WS, 'diagnostics', '*.jsonl'))):
        try:
            head, attempts = load(path)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if head.get('sm') == 'v7' and head.get('mode') == 'auto':
            out.append((os.path.basename(path)[:-6], head, attempts))
    return out


class Replay(unittest.TestCase):
    def test_strict_matches_recorder_on_all_v7_runs(self):
        runs = v7_runs()
        self.assertGreaterEqual(len(runs), 10)
        n = 0
        for name, head, attempts in runs:
            for rec in attempts:
                if 'saved_this' not in rec or rec.get('status', 'done') not in ('done', None):
                    continue
                d = rule.decide(rec, eval_ok(head, rec))
                ex = rec.get('export')
                if ex is None:          # recorded before P2: the recorder applied the strict rule
                    self.assertEqual(d['strict_save'], rec['saved_this'], f'{name}/{rec["attempt"]}')
                else:                   # P2 recordings: both decisions stored, the applied one in saved_this
                    self.assertEqual((d['strict_save'], d['act_save']), (ex['strict_save'], ex['act_save']),
                                     f'{name}/{rec["attempt"]}')
                    self.assertEqual(rec['saved_this'], ex['act_save'] if ex['mode'] == 'act' else ex['strict_save'])
                n += 1
        self.assertGreater(n, 30)

    def test_v78_c2_only_pure_hand_overshoot_waived(self):
        head, attempts = load(V78)
        self.assertEqual(len(attempts), 3)
        for rec in attempts:
            d = rule.decide(rec, eval_ok(head, rec))
            self.assertFalse(d['strict_save'])
            self.assertFalse(rec['saved_this'])
            self.assertTrue(d['act_save'], d['act_reasons'])
            self.assertEqual(d['classes'], ['waived'] * len(d['reasons']))
            self.assertEqual(sorted(w['phase'] for w in d['waived']), [1, 5])
            self.assertTrue(all(r.startswith('overshoot phase') for r in d['reasons']))

    def test_other_variants_never_act_saved(self):
        for name, head, attempts in v7_runs():
            for rec in attempts:
                if (rec.get('v7') or {}).get('variant') != rule.VARIANT:
                    self.assertFalse(rule.decide(rec, eval_ok(head, rec))['act_save'], f'{name}/{rec["attempt"]}')


class EdgeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        head, attempts = load(V78)
        cls.base = attempts[0]
        cls.ok = eval_ok(head, cls.base)

    def mutate(self, fn, reasons=None, eval_flag=None, steps=None):
        rec = copy.deepcopy(self.base)
        fn(rec)
        return rule.decide(rec, self.ok if eval_flag is None else eval_flag, reasons, steps)

    def assertRejected(self, d, text):
        self.assertFalse(d['act_save'])
        self.assertTrue(any(text in r for r in d['act_reasons']), d['act_reasons'])

    def test_base_kept(self):
        self.assertTrue(self.mutate(lambda r: None)['act_save'])

    def test_clean_attempt_saved_by_both(self):
        def fn(r):
            for key in ('above_blue', 'carry'):
                r['moves'][key]['overshoot'].update(hand_violated=False, violated=False, max_hand_mm=-0.01)
            r['reject_reasons'] = []
        d = self.mutate(fn)
        self.assertTrue(d['strict_save'] and d['act_save'], d['act_reasons'])
        self.assertEqual(d['waived'], [])

    def test_mixed_reference_and_hand(self):
        def fn(r):
            s = r['moves']['carry']['overshoot']
            s.update(ref_violated=True, max_ref_mm=0.01, max_ref_m=1e-5)
            r['reject_reasons'][1] = 'overshoot phase 5: ref 0.01 mm, hand 0.5962 mm'
        self.assertRejected(self.mutate(fn), 'nominal reference past goal')

    def test_reference_only(self):
        def fn(r):
            s = r['moves']['above_blue']['overshoot']
            s.update(ref_violated=True, hand_violated=False, max_ref_mm=0.02, max_hand_mm=-0.1)
            r['reject_reasons'][0] = 'overshoot phase 1: ref 0.02 mm, hand -0.1 mm'
        self.assertRejected(self.mutate(fn), 'nominal reference past goal')

    def test_message_disagrees_with_summary(self):
        def fn(r):
            r['reject_reasons'][1] = 'overshoot phase 5: ref 0.0 mm, hand 0.9 mm'
        self.assertRejected(self.mutate(fn), 'disagrees')

    def test_missing_structured_summary(self):
        def fn(r):
            del r['moves']['carry']['overshoot']['ref_violated']
        self.assertRejected(self.mutate(fn), 'without structured monitor summary')

    def test_unexpected_phase_and_unknown_reason(self):
        d = self.mutate(lambda r: r['reject_reasons'].append('overshoot phase 2: ref 0.0 mm, hand 0.1 mm'))
        self.assertRejected(d, 'unexpected phase 2')
        self.assertRejected(self.mutate(lambda r: r['reject_reasons'].append('something new')), 'something new')

    def test_other_v7_reasons(self):
        for reason in ['capped phase 5 (hand not settled)', 'phase carry never ran',
                       'command past goal phase 5 (exact, float32): 2 steps, first at total 700: x, max 1e-6 m',
                       'command step over 1.8 mm in phase 5: 1 steps', 'over 1200 steps (1201)']:
            self.assertRejected(self.mutate(lambda r, x=reason: r['reject_reasons'].append(x)), reason)

    def test_explicit_conditions(self):
        cases = [
            (lambda r: r['v7'].update(variant='custom'), 'controller is not'),
            (lambda r: r.update(label='dropped_in_transit'), 'diag label'),
            (lambda r: r.update(lift_step=None), 'no lift'),
            (lambda r: r.update(lost_step=700), 'lost in transit'),
            (lambda r: r['flags'].append('blue_tipped'), 'flag blue_tipped'),
            (lambda r: r.pop('flags'), 'flags missing'),
            (lambda r: r['capped'].append(4), 'capped phases'),
            (lambda r: r['phase_steps'].pop(), 'phases run 7'),
            (lambda r: r['moves']['carry']['settle'].update(first_c2=None), 'not ended by C2'),
            (lambda r: r['moves']['carry']['settle'].update(settle_step=400), 'not ended by C2'),
            (lambda r: r['end_reasons'].__setitem__(4, 'cap'), 'end reason'),
            (lambda r: r['cmd_check'].update(cmd_violated=True, n_fails=3), 'command past goal'),
            (lambda r: r.pop('cmd_check'), 'cmd_check missing'),
            (lambda r: r['along'].update(n_step_over=2), 'step over limit'),
            (lambda r: r['along'].update(infeasible=1), 'infeasible'),
            (lambda r: r['along'].pop('infeasible'), 'along summary missing'),
            (lambda r: r['segments']['5'].update(cups_xy_at_place_start_mm=3.01), 'place start'),
            (lambda r: r['segments']['5'].pop('cups_xy_at_place_start_mm'), 'place start missing'),
        ]
        for fn, text in cases:
            self.assertRejected(self.mutate(fn), text)
        self.assertTrue(self.mutate(lambda r: r['segments']['5'].update(cups_xy_at_place_start_mm=3.0))['act_save'])

    def test_eval_failure_steps_and_missing_record(self):
        self.assertRejected(self.mutate(lambda r: None, eval_flag=False), 'state machine or eval')
        self.assertRejected(self.mutate(lambda r: None, steps=1201), 'over 1200')
        d = rule.decide(None, True, [], 900)
        self.assertTrue(d['strict_save'])            # strict rule never needed the record
        self.assertRejected(d, 'diagnostic record missing')


def write_table():
    table = []
    for name, head, attempts in v7_runs():
        for rec in attempts:
            d = rule.decide(rec, eval_ok(head, rec))
            ex = rec.get('export')
            table.append(dict(run=name, attempt=rec['attempt'], variant=(rec.get('v7') or {}).get('variant'),
                              recorded_saved=rec.get('saved_this') if ex is None else ex['strict_save'],
                              export_mode=None if ex is None else ex['mode'], strict_save=d['strict_save'], act_save=d['act_save'],
                              reasons=d['reasons'], classes=d['classes'], act_reasons=d['act_reasons'],
                              waived=d['waived'], place_start_xy_mm=d['place_start_xy_mm']))
    out = os.path.join(WS, 'experiment_records', 'p2_export_check.json')
    with open(out, 'w') as f:
        json.dump(dict(rule_version=rule.VERSION, attempts=len(table),
                       strict_matches_recorder=sum(t['strict_save'] == t['recorded_saved'] for t in table),
                       act_saved=[f'{t["run"]}/{t["attempt"]}' for t in table if t['act_save']], replay=table), f, indent=1)
    return out, table


if __name__ == '__main__':
    result = unittest.main(exit=False, verbosity=1).result
    if result.wasSuccessful():
        out, table = write_table()
        print(f'wrote {out}: {len(table)} attempts, act-saved {[f"{t["run"]}/{t["attempt"]}" for t in table if t["act_save"]]}')
    sys.exit(0 if result.wasSuccessful() else 1)
