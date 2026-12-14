import unittest
import numpy as np
from pycocotools import mask as mask_utils
from utils.experiments.gallery_ablation import events as ev
from utils.experiments.gallery_ablation.command import select_targets
from utils.experiments.gallery_ablation.replay import target_drop

SPEC = dict(minimum_gap_frames=2, long_gap_frames=16)


def box(x):
    m = np.zeros((20, 40), dtype=np.uint8, order='F')
    m[5:15, x:x + 8] = 1
    return mask_utils.encode(m)


A, B = box(2), box(25)


def frames(entries):
    """{frame: [(id, rle)]}"""
    return {f: list(v) for f, v in entries.items()}


class EventTests(unittest.TestCase):
    def test_correct_recovery_after_gap(self):
        truth = frames({0: [(1, A)], 1: [(1, A)], 5: [(1, A)]})
        pred = frames({0: [(7, A)], 1: [(7, A)], 5: [(7, A)]})
        e = ev.return_events(ev.match(truth, pred, .5), truth, SPEC)
        self.assertEqual([(x['outcome'], x['gap'], x['cause']) for x in e], [('correct', 3, 'not_annotated')])

    def test_new_id_is_missed_recovery_and_gap_cause_detector_miss(self):
        truth = frames({0: [(1, A)], 1: [(1, A)], 2: [(1, A)], 3: [(1, A)], 4: [(1, A)]})
        pred = frames({0: [(7, A)], 4: [(9, A)]})
        e = ev.return_events(ev.match(truth, pred, .5), truth, SPEC)
        self.assertEqual((e[0]['outcome'], e[0]['cause'], e[0]['annotated_gap_frames']), ('new_id', 'detector_miss', 3))

    def test_wrong_id_when_returning_object_takes_another_cars_identity(self):
        truth = frames({0: [(1, A), (2, B)], 4: [(1, A)]})
        pred = frames({0: [(7, A), (8, B)], 4: [(8, A)]})
        e = ev.return_events(ev.match(truth, pred, .5), truth, SPEC)
        self.assertEqual([x['outcome'] for x in e], ['wrong_id'])
        claims = ev.reassociation_claims(ev.match(truth, pred, .5), pred, SPEC)
        self.assertEqual([(c['pred'], c['status']) for c in claims], [(8, 'incorrect')])

    def test_short_gap_ignored_and_long_stratum(self):
        truth = frames({0: [(1, A)], 2: [(1, A)], 30: [(1, A)]})
        pred = frames({0: [(7, A)], 2: [(7, A)], 30: [(7, A)]})
        e = ev.return_events(ev.match(truth, pred, .5), truth, SPEC)
        self.assertEqual([(x['gap'], x['long']) for x in e], [(27, True)])

    def test_unscored_claim_when_reappearing_on_false_positive(self):
        truth = frames({0: [(1, A)]})
        pred = frames({0: [(7, A)], 5: [(7, B)]})
        claims = ev.reassociation_claims(ev.match(truth, pred, .5), pred, SPEC)
        self.assertEqual(claims[0]['status'], 'unscored')

    def test_rates_and_tests(self):
        self.assertAlmostEqual(ev.summarize_returns([dict(outcome='correct'), dict(outcome='new_id')])['recovery_rate'], .5)
        lo, hi = ev.wilson(5, 10)
        self.assertTrue(lo < .5 < hi)
        self.assertAlmostEqual(ev.mcnemar_exact(0, 6), 0.03125)
        self.assertEqual(ev.mcnemar_exact(0, 0), 1.0)

    def test_blackout_drop_removes_only_target(self):
        record = {'rles': [A, B]}
        self.assertEqual(target_drop(record, A, dict(drop_iou=.3, drop_inside=.5)), {0})


class TargetSelectionTests(unittest.TestCase):
    def test_targets_need_enrollment_and_return_coverage(self, tmp=None):
        import tempfile, os
        rle = A['counts'].decode()
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            for frame in range(100):
                f.write(f'{frame} 1001 1 20 40 {rle}\n')
                if frame < 30:
                    f.write(f'{frame} 1002 1 20 40 {rle}\n')
            name = f.name
        try:
            spec = dict(enrollment_annotated_frames=25, frames=25, return_window_frames=30, minimum_return_annotations=10)
            self.assertEqual(select_targets(name, 100, spec), [dict(gt=1001, start=24, end=49, stop=79)])
            spec['enrollment_annotated_frames'] = 5
            self.assertEqual([t['start'] for t in select_targets(name, 200, spec)], [4, 63])
        finally:
            os.unlink(name)


if __name__ == '__main__':
    unittest.main()
