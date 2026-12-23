"""HIKARI ambiguity metadata cannot use held-out labels as training evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from data.preProcessing.feature_engineering.pipeline import BASE_NUMERIC
from data.preProcessing.utils import ambiguity


def row(label,year=2021,**changes):
    value=dict.fromkeys(BASE_NUMERIC,0.)
    value.update(duration=1.,fwd_packets=2.,fwd_bytes=10.,protocol='tcp',label=label,
        source_dataset=f'HIKARI{year}/capture',src_ip='192.0.2.1',dst_ip='192.0.2.2')
    value.update(changes)
    return value


class AmbiguityTests(unittest.TestCase):
    def test_train_known_and_evaluation_own_conflicts_are_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); train=root/'train.parquet'; evaluation=root/'test.parquet'
            original=pd.DataFrame([row(0),row(1,2022)])
            original.to_parquet(train,index=False)
            frame=pd.DataFrame([row(1),row(0,duration=2),row(1,duration=2),row(0,source_dataset='other')])
            frame.to_parquet(evaluation,index=False)
            training=ambiguity.build_registry(train,root/'train.sqlite')
            own=ambiguity.build_registry(evaluation,root/'test.sqlite',usage='evaluation_diagnostic')
            self.assertEqual(training['conflicting_groups'],1)
            self.assertEqual(training['conflicting_rows'],2)
            with ambiguity.AmbiguityReader(root/'train.sqlite',training=True) as known, ambiguity.AmbiguityReader(root/'test.sqlite') as diagnostic:
                self.assertEqual(known.flags(frame).tolist(),[True,False,False,False])
                self.assertEqual(diagnostic.flags(frame).tolist(),[False,True,True,False])
            with self.assertRaisesRegex(ValueError,'Evaluation registry'):
                ambiguity.AmbiguityReader(root/'test.sqlite',training=True)
            pd.testing.assert_frame_equal(pd.read_parquet(train),original)
            self.assertEqual(ambiguity.build_registry(train,root/'train.sqlite'),training)
            self.assertEqual(own['provenance']['usage'],'evaluation_diagnostic')

    def test_keys_exclude_identifiers_and_preserve_null_measurements(self):
        frame=pd.DataFrame([row(0),row(1,2022,src_ip='203.0.113.1'),row(1,fwd_bytes=None)])
        keys=ambiguity.observation_keys(frame)
        self.assertEqual(keys.iloc[0],keys.iloc[1])
        self.assertNotEqual(keys.iloc[0],keys.iloc[2])
        ports=pd.DataFrame([row(0,dst_port=80),row(1,dst_port=443)])
        self.assertEqual(ambiguity.observation_keys(ports,drop_ports=True).nunique(),1)
        self.assertEqual(ambiguity.observation_keys(ports).nunique(),2)

    def test_transactional_resume_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); source=root/'train.parquet'; output=root/'registry.sqlite'
            pd.DataFrame([row(0),row(1),row(0,duration=2)]).to_parquet(source,index=False)
            original=ambiguity.observation_keys; calls=0
            def interrupted(*args,**kwargs):
                nonlocal calls
                calls+=1
                if calls==2: raise KeyboardInterrupt('interruption')
                return original(*args,**kwargs)
            with patch.object(ambiguity,'observation_keys',side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt): ambiguity.build_registry(source,output,batch_size=1)
            result=ambiguity.build_registry(source,output,batch_size=1)
            self.assertEqual(result['hikari_rows'],3)
            self.assertEqual(result['conflicting_rows'],2)
            manifest=output.with_suffix('.json'); broken=json.loads(manifest.read_text()); broken['sha256']='invalid'
            manifest.write_text(json.dumps(broken))
            with self.assertRaisesRegex(ValueError,'fingerprint changed'): ambiguity.build_registry(source,output,batch_size=1)


if __name__=='__main__': unittest.main()
