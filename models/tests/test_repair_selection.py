import unittest

from models.neural.repair_selection import pilot_gate


class PilotGateTests(unittest.TestCase):
    def test_rejects_degenerate_short_pilot(self):
        history = [dict(selection_score=.52, macro_partial_auc=.52),
                   dict(selection_score=.52, macro_partial_auc=.52)]
        result = pilot_gate(history, best_round=2, patience=10, development_fpr=0.)
        self.assertFalse(result['passed'])
        self.assertIn('best round did not exceed patience', result['failed_gates'])
        self.assertIn('selection score did not change', result['failed_gates'])

    def test_accepts_rising_low_fpr_ranking_with_budget(self):
        history = [dict(selection_score=.52 + .01 * i,
                        macro_partial_auc=.52 + .01 * i) for i in range(12)]
        result = pilot_gate(history, best_round=12, patience=10, development_fpr=.005)
        self.assertTrue(result['passed'])
        self.assertFalse(pilot_gate(history, 12, 10, .02)['passed'])


if __name__ == '__main__':
    unittest.main()
