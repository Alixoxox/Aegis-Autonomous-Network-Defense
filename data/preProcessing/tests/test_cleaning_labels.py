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


if __name__ == "__main__":
    unittest.main()
