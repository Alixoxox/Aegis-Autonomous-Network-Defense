import unittest

import numpy as np

from models.neural.repair_diagnosis import operating_points


class OperatingPointTests(unittest.TestCase):
    def test_binding_capture_and_ties_explain_lost_recall(self):
        # A small capture has ten tied benign scores above every attack.
        labels = np.r_[np.zeros(1000), np.zeros(10), np.ones(20)]
        scores = np.r_[np.zeros(1000), np.full(10, 3.), np.full(20, 2.)]
        groups = np.r_[np.zeros(1000), np.ones(10), np.zeros(20)]
        report = operating_points(labels, scores, groups)
        self.assertEqual(report['pooled']['recall'], 1.)
        self.assertEqual(report['shared']['recall'], 0.)
        self.assertEqual(report['shared']['false_positive_rate'], 0.)
        self.assertEqual(report['binding_captures'], ['1.0'])
        driver = next(row for row in report['captures'] if row['capture'] == '1.0')
        self.assertEqual(driver['benign_tied_at_boundary'], 10)
        self.assertEqual(driver['allowed_false_positives'], 0)

    def test_float32_tie_is_strictly_excluded(self):
        report = operating_points([0, 0, 1], np.array([1., 1., 2.], dtype=np.float32), [0, 0, 0])
        self.assertGreater(report['shared']['threshold'], 1.)
        self.assertEqual(report['shared']['false_positive_rate'], 0.)
        self.assertEqual(report['shared']['recall'], 1.)

    def test_attack_only_capture_cannot_calibrate(self):
        report = operating_points([0, 1], [0., 2.], ['benign', 'attack'])
        attack = next(row for row in report['captures'] if row['capture'] == 'attack')
        self.assertIsNone(attack['local_threshold'])
        self.assertIsNone(attack['shared']['false_positive_rate'])
        with self.assertRaisesRegex(ValueError, 'benign'):
            operating_points([1], [1.], ['attack'])

    def test_invalid_vectors_fail_closed(self):
        for labels, scores, groups in [([0], [np.nan], [0]), ([2], [1.], [0]), ([0], [1.], [0, 1])]:
            with self.subTest(labels=labels, scores=scores, groups=groups):
                with self.assertRaises(ValueError):
                    operating_points(labels, scores, groups)


if __name__ == '__main__':
    unittest.main()
