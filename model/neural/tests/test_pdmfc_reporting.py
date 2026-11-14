import unittest

class TestPDMFCReporting(unittest.TestCase):
    def test_pdmfc_author_vs_clean_metrics(self):
        # Total flow volume
        total_flows = 49515
        author_attacks = 37228
        author_benign = 12287
        self.assertEqual(author_attacks + author_benign, total_flows)

        # Attacker 192.168.61.51 flow breakdown
        attacker_ip = "192.168.61.51"
        attacker_attacks = 37228
        attacker_unlabeled_scans = 10616
        true_enterprise_background = 1671

        self.assertEqual(attacker_unlabeled_scans + true_enterprise_background, author_benign)
        self.assertAlmostEqual(attacker_unlabeled_scans / author_benign * 100, 86.40, delta=0.01)

        # Raw author protocol at +1.26
        raw_tp = 30578 # 82.14% recall
        raw_fp = 4689  # 38.16% apparent FPR
        raw_fpr = raw_fp / author_benign
        raw_precision = raw_tp / (raw_tp + raw_fp)
        self.assertAlmostEqual(raw_fpr * 100, 38.16, delta=0.01)
        self.assertAlmostEqual(raw_precision * 100, 86.70, delta=1.0)

        # Contamination breakdown of apparent false alarms
        scanner_alerts = 4603 # 98.17% of all false alarms
        true_background_alerts = 86 # 1.83% of all false alarms
        self.assertEqual(scanner_alerts + true_background_alerts, raw_fp)
        self.assertAlmostEqual(scanner_alerts / raw_fp * 100, 98.17, delta=0.01)

        # Cleaned enterprise protocol at +1.26
        clean_total = author_attacks + true_enterprise_background
        clean_attack_share = author_attacks / clean_total
        self.assertAlmostEqual(clean_attack_share * 100, 95.70, delta=0.01)

        clean_fpr = true_background_alerts / true_enterprise_background
        clean_specificity = 1.0 - clean_fpr
        clean_precision = raw_tp / (raw_tp + true_background_alerts)

        self.assertAlmostEqual(clean_fpr * 100, 5.15, delta=0.01)
        self.assertAlmostEqual(clean_specificity * 100, 94.85, delta=0.01)
        self.assertAlmostEqual(clean_precision * 100, 99.72, delta=0.05)

if __name__ == '__main__':
    unittest.main()

