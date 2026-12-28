import unittest

import pandas as pd

from data.preProcessing.utils.cleaning import _clean_source


class TestCleaningLabels(unittest.TestCase):
    def test_uwf_hostdata25_duplicate_uses_valid_attack_tactic(self):
        raw = pd.DataFrame({
            "label": ["False", "True", "Duplicate", "Duplicate"],
            "attack_category": ["none", "Collection", "Credential Access", "none"],
            "attack_technique": ["none", "T1059", "Duplicate", "Duplicate"],
            "_uid": ["benign", "collection", "credential", "unknown"],
            "source_dataset": ["UWF-HostData25"] * 4,
        })
        mapping = {column: column for column in raw.columns}

        cleaned, _ = _clean_source(
            raw,
            mapping,
            "UWF-ZeekData/UWF-HostData25/Credential_Access.csv",
            False,
            "uwf",
        )

        self.assertEqual(cleaned["label"].iloc[:3].tolist(), [0, 1, 1])
        self.assertTrue(pd.isna(cleaned["label"].iloc[3]))
        self.assertEqual(cleaned.loc[2, "attack_category"], "mitre:credential_access")
        self.assertTrue(pd.isna(cleaned.loc[2, "attack_technique"]))




    def test_uwf_preserves_source_labels_without_filename_inference(self):
        raw = pd.DataFrame({
            "label": ["False", "True", None],
            "attack_category": ["none", "Execution", None],
            "attack_technique": ["none", "T1059", None],
            "_uid": ["benign", "attack", "unknown"],
            "source_dataset": ["UWF-ZeekDataFall24-2"] * 3,
        })

        cleaned, _ = _clean_source(
            raw,
            {column: column for column in raw.columns},
            "UWF-ZeekDataFall24-2/Benign.csv",
            False,
            "uwf",
        )

        self.assertEqual(cleaned["label"].iloc[:2].tolist(), [0, 1])
        self.assertTrue(pd.isna(cleaned["label"].iloc[2]))

    def test_cic2017_attack_names_and_unknown_labels(self):
        labels = [
            "BENIGN", "DDoS", "PortScan", "Bot", "Infiltration",
            "FTP-Patator", "SSH-Patator", "DoS Hulk", "Heartbleed",
            "Web Attack � Brute Force", "Web Attack � XSS",
            "Web Attack � Sql Injection", None, "unmapped-label",
        ]
        raw = pd.DataFrame({
            "label": labels,
            "_uid": [str(i) for i in range(len(labels))],
            "source_dataset": ["cic-2017"] * len(labels),
        })
        cleaned, _ = _clean_source(
            raw, {column: column for column in raw.columns},
            "cic-2017/test.csv", False, "cic",
        )

        self.assertEqual(cleaned["label"].iloc[:12].tolist(), [0] + [1] * 11)
        self.assertTrue(cleaned["label"].iloc[12:].isna().all())
        self.assertEqual(cleaned["attack_category"].iloc[0], "benign")
        self.assertEqual(
            cleaned["attack_category"].iloc[1:12].tolist(),
            [
                "cic:ddos", "cic:portscan", "cic:bot", "cic:infiltration",
                "cic:ftp_patator", "cic:ssh_patator", "cic:dos_hulk",
                "cic:heartbleed", "cic:web_attack_brute_force",
                "cic:web_attack_xss", "cic:web_attack_sql_injection",
            ],
        )
        self.assertTrue(cleaned["attack_category"].iloc[12:].isna().all())

if __name__ == "__main__":
    unittest.main()
