"""Offline unit and E50 regression tests. Run with python3 -I offline-checks/test_p15_descent.py."""
import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p15_descent as p


def track(n):
    xyz = [(0., 0., .12)] * n
    return p.Track(list(range(1, n+1)), xyz.copy(), xyz.copy(), [(.1, 0., 0.)] * n,
                   grip=[-1.] * n, adelta=[.1] * n)


class Events(unittest.TestCase):
    def test_peak_before_open_and_net_return(self):
        tr = track(6)
        tr.hand[2] = (.003, .004, .12)
        tr.hand[4] = (.1, 0., .12)
        h = p.hold_slip(tr, 1, 5)
        self.assertEqual((h['peak_rel_xy_mm'], h['peak_rel_xy_step'], h['hand_rel_blue_change']), (5, 3, 0))
        self.assertEqual(p.hold_slip(tr, 1, None)['peak_rel_xy_mm'], 100)

    def test_lag_windows_and_unobserved(self):
        for x, value in [(None, (None, None)), (100, (None, None)), (101, (True, False)),
                         (102, (True, True)), (110, (True, True)), (111, (False, True)), (112, (False, False))]:
            d = p.loss_lag(x)
            self.assertEqual((d['X_b0_9'], d['X_b1_10']), value)

    def test_complete_windows(self):
        tr = track(220)
        self.assertEqual([v['b'] for v in p.boundaries(tr, 91, 111)], [101])
        self.assertFalse(p.boundaries(tr, 92, 111))
        self.assertFalse(p.boundaries(tr, 91, 110))

    def test_release_rounding(self):
        tr = track(5)
        tr.grip = [-1., -.03, -0., 0., .3]
        self.assertEqual(p.open_cmd(tr, 1), 4)

    def test_recovery_requires_observation(self):
        tr = track(12)
        for i in [1, 5, 6, 7]:
            tr.d[i] = (20, 20, 110)
        e = p.events(tr, 1, 8)
        self.assertEqual([e[k] for k in ('A', 'X', 'B', 'X3', 'B3')], [2, 3, 6, 3, None])
        self.assertEqual(p.events(tr, 1, 9)['B3'], 6)

    def test_exact_drop_threshold(self):
        tr = track(11)
        tr.d = [(0, 0, 110)] * 11
        tr.hand = [(0., 0., .523 - i * .0005) for i in range(11)]
        self.assertEqual(p.descent_onset(tr, 1, None, 5), 1)
        self.assertIsNone(p.descent_onset(tr, 1, 11, 5))


class Pairing(unittest.TestCase):
    def setUp(self):
        run = Path(p.REPO) / 'outputs/v5_ckpt_dev/b1/044936'
        self.off = p.jl(next(run.glob('20*.jsonl')))
        self.log = p.jl(run / 'diag.jsonl')

    def test_reject_bad_pair_or_settings(self):
        ref = {}
        p.validate_run('b1', '044936', self.off, self.log, ref)
        for issue in ('missing', 'duplicate', 'order', 'instruction', 'lighting', 'seed', 'position', 'status'):
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                off = copy.deepcopy(self.off)
                if issue == 'missing':
                    off.pop(1)
                elif issue == 'duplicate':
                    off[1] = off[2]
                elif issue == 'order':
                    off[1], off[2] = off[2], off[1]
                elif issue == 'instruction':
                    off[1]['instruction'] += ' changed'
                elif issue == 'lighting':
                    off[1]['factors']['lighting']['rect_light'][0] += 1
                elif issue == 'seed':
                    off[0]['seed'] = 20261219
                elif issue == 'position':
                    off[1]['factors']['object_position']['blue_cup'][0] += .01
                else:
                    off[1]['status'] = 'succeeded'
                p.validate_run('b1', '044936', off, self.log, ref)

    def test_b2_cannot_reuse_five_rounds(self):
        with self.assertRaises(ValueError):
            p.validate_run('b2', '044936', self.off, self.log, {})

    def test_b2_layout_with_synthetic_records(self):
        # Temporary fixtures exercise both readers and output isolation. No rollout process.
        with tempfile.TemporaryDirectory() as tmp:
            for ck in p.PAIR:
                folder = Path(tmp) / 'outputs/v5_ckpt_dev/b2' / ck
                folder.mkdir(parents=True)
                model = str(folder / 'pretrained_model')
                off = [dict(self.off[0], checkpoint=model, seed=20261219)]
                argv = [f'--policy_checkpoint_path={model}', '--policy_type=lerobot-act',
                        '--seed=20261219', '--eval_rounds=30', '--num_envs=1', '--policy_action_horizon=100']
                log = [dict(type='header', argv=argv)]
                for i in range(30):
                    record = copy.deepcopy(self.off[1])
                    record['episode'] = i
                    record['factors']['lighting']['rect_light'][0] += i
                    off.append(record)
                    log.append(dict(type='attempt', attempt=i, rollout_status='timeout',
                                    steps=2, trace_full=self.log[1]['trace_full'][:1]))
                for name, data in [('20260101-test.jsonl', off), ('diag.jsonl', log)]:
                    (folder / name).write_text(''.join(json.dumps(r) + '\n' for r in data))
            with patch.object(p, 'REPO', tmp), patch.object(p, 'OUT', tmp), patch.object(sys, 'argv', ['p15', 'b2']):
                with contextlib.redirect_stdout(io.StringIO()):
                    p.main()
            result = json.loads((Path(tmp) / 'b2/p15_summary.json').read_text())
            self.assertFalse((Path(tmp) / 'p15_summary.json').exists())
            self.assertEqual((len(result['rows']), result['paired']['neither']), (60, 30))
            self.assertEqual(result['paired']['mcnemar_two_sided'], 1)
            self.assertIsNone(result['chunks']['ratio_median'])

    def test_offline_regression(self):
        with tempfile.TemporaryDirectory() as out, patch.object(p, 'OUT', out), patch.object(sys, 'argv', ['p15', 'b1']):
            with contextlib.redirect_stdout(io.StringIO()):
                p.main()
            data = json.loads((Path(out) / 'p15_summary.json').read_text())
        t, c = data['totals'], data['paired']
        self.assertEqual([t[k] for k in ('n', 'lift', 'A', 'X', 'B', 'X3', 'B3', 'successes_after_B')],
                         [25, 15, 14, 11, 3, 11, 3, 1])
        self.assertEqual([t[k] for k in ('X_b0_9', 'X_b1_10', 'timing_unstable', 'class_sensitive')], [1, 3, 6, 5])
        self.assertEqual((data['chunks']['complete'], len(data['demos'])), (45, 50))
        self.assertEqual((c['both'], c['only_044936'], c['only_056170'], c['neither']), (1, 1, 0, 3))
        self.assertEqual((c['delta'], c['mcnemar_two_sided']), (.2, 1))


if __name__ == '__main__':
    unittest.main()
