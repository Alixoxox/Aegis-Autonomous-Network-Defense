import unittest
import numpy as np
import pandas as pd
from models.neural import training

class RecoverySelectionTests(unittest.TestCase):
    def test_source_offsets_expose_shared_threshold_failure(self):
        y=[0,1,0,1]; z=[-10,-9,9,10]; sources=[0,0,1,1]
        old=training.selection_statistics(y,z,sources)
        new=training.recovery_selection_statistics(y,z,sources,sources)
        self.assertEqual(old["selection_score"],1.)
        self.assertEqual(new["macro_recall"],.5)
        self.assertEqual(new["worst_capture_fpr"],0.)

    def test_benign_only_capture_constrains_cutoff(self):
        r=training.recovery_selection_statistics([0,1,0],[-1,1,4],[0,0,1],[0,0,1])
        self.assertEqual(r["macro_recall"],0.)
        self.assertIn("1",r["capture_fpr"])

    def test_dataset_not_shard_balanced(self):
        r=training.recovery_selection_statistics([0,1,0,1,0,1],[-1,2,-1,2,3,1],[0,0,1,1,2,2],[0,0,0,0,1,1])
        self.assertEqual(r["macro_recall"],0.)
        # One dataset gets two captures but one vote.
        r=training.recovery_selection_statistics([0,1,0,1,0,1],[-1,2,-1,2,-1,-2],[0,0,1,1,2,2],[0,0,0,0,1,1])
        self.assertEqual(r["macro_recall"],.5)

    def test_ton_shards_share_day(self):
        meta=pd.DataFrame({"source_dataset":["processed_network_dataset/a","processed_network_dataset/b"],"timestamp":["2019-04-25T00:00:00Z","2019-04-25T12:00:00Z"]})
        names=training.capture_group_names(meta)
        self.assertEqual(names.iloc[0],names.iloc[1])
        with self.assertRaisesRegex(ValueError,"timestamp"):
            training.capture_group_names(meta.drop(columns="timestamp"))
