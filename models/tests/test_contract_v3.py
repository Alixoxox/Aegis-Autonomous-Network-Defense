"""Small numerical/contract checks for v3 objective and deployment policies."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.neural import data, inference
from models.xgboost_final import tree_baseline


class ContractV3Tests(unittest.TestCase):
    def test_global_normalizer_preserves_supplement_share(self):
        config=dict(training_rows={'R':100,'A':1000,'S':50},
                    supplementary_loss_audit={'effective_supplementary_mass':{'A':{'scan':5.},'S':{'scan':5.}}})
        scale=data.classifier_weight_normalizer(config,'raw+scapy+aug')
        self.assertAlmostEqual(scale*110,1150)
        self.assertAlmostEqual(scale*10/(scale*110),10/110)
        self.assertEqual(data.classifier_weight_normalizer(config,'raw'),1.)

    def test_iterator_scales_all_classifier_rows_but_not_novelty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            real=root/'real.parquet'; synthetic=root/'synthetic.parquet'
            pd.DataFrame({'numeric__x':[1.,2.],'label':[0,1],
                          'source_dataset':['cic-2017/a']*2,'attack_family':['benign','scan']}).to_parquet(real,index=False)
            pd.DataFrame({'numeric__x':[-1.,-2.],'label':[0,1],
                          'source_dataset':['scapy/a']*2,'attack_family':['benign','scan']}).to_parquet(synthetic,index=False)
            config=dict(model_features=['numeric__x'],training_files={'R':str(real),'S':str(synthetic)},
                        real_group_weights={data._key('CIC-IDS2017',0,'benign'):1.,data._key('CIC-IDS2017',1,'scan'):1.},
                        benign_source_weights={'CIC-IDS2017':1.},supplementary_loss_scales={'S':.1},
                        classifier_weight_normalizer=3.)
            weights={float(x[0]):float(w) for _,xx,_,ww in data.iter_buffers(config,'raw+scapy',0) for x,w in zip(xx,ww)}
            np.testing.assert_allclose([weights[1.],weights[2.],weights[-1.],weights[-2.]],[3.,3.,.3,.3])
            novelty=list(data.iter_buffers(config,'raw+scapy',0,benign_only=True))
            self.assertEqual(novelty[0][3].tolist(),[1.])

    def test_measurement_profiles_are_independent_of_source_names(self):
        frame=pd.DataFrame({'source_dataset':['made-up-network','cic-2017/a']})
        self.assertFalse(inference.validate_measurements(frame).scorable.any())
        self.assertTrue(inference.validate_measurements(frame,'captured_payload_v1').scorable.all())
        frame['fwd_ip_bytes']=[20.,-1.]; frame['bwd_ip_bytes']=[0.,0.]
        result=inference.validate_measurements(frame,'sequence_payload_v1')
        self.assertEqual(result.scorable.tolist(),[True,False])
        self.assertEqual(result.reason.iloc[1],'invalid_counter_evidence')
        with self.assertRaises(ValueError): inference.validate_measurements(frame,'typo')

    def test_numeric_clip_is_explicit(self):
        values=np.array([[100.,1.]])
        names=['numeric__duration','missing__duration']
        self.assertEqual(inference.prepare_values(values,names)[0,0],10.)
        self.assertEqual(inference.prepare_values(values,names,None)[0,0],100.)
        with self.assertRaises(ValueError): inference.prepare_values(values,names,0.)

    def test_classifier_only_alert_retains_novelty_signal_and_legacy_schema(self):
        classifier=torch.nn.Linear(1,1)
        with torch.no_grad(): classifier.weight.fill_(0.); classifier.bias.fill_(-1.)
        novelty=torch.nn.Linear(1,1)
        with torch.no_grad(): novelty.weight.fill_(0.); novelty.bias.fill_(0.)
        contract=dict(model_features=['numeric__x'],threshold=0.,novelty_threshold=.1,
                      contract_version=3,numeric_clip=None,alert_policy='classifier_only')
        detector=dict(contract=contract,classifier=classifier,novelty=novelty)
        frame=pd.DataFrame({'numeric__x':[2.]})
        result=inference.predict_features(frame,detector)
        self.assertTrue(result.is_unknown.iloc[0]); self.assertFalse(result.alert.iloc[0])
        self.assertEqual(result.status.iloc[0],'suspicious')
        del contract['contract_version']
        self.assertNotIn('alert',inference.predict_features(frame,detector))

    def test_unmapped_census_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.parquet'
            pd.DataFrame({'label':[1],'source_dataset':['cic-2017/a'],'attack_family':['unmapped']}).to_parquet(path,index=False)
            with self.assertRaisesRegex(ValueError,'families'): data._census(path)

    def test_tree_profiles_and_seed(self):
        settings={'threads':1}
        legacy=tree_baseline.resolved_parameters({},settings)
        modern=tree_baseline.resolved_parameters({'contract_version':3,'seed':43},settings)
        self.assertEqual(legacy['subsample'],1.)
        self.assertEqual(modern['subsample'],.8)
        self.assertEqual(modern['colsample_bytree'],.8)
        self.assertEqual(modern['min_child_weight'],5)
        self.assertEqual(modern['seed'],43)

    def test_v3_tree_fits_same_supplemented_rows_with_threshold_free_selection(self):
        from .test_selection import TreeTests
        import json
        with tempfile.TemporaryDirectory() as tmp:
            config,_=TreeTests()._fixture(tmp)
            config.update(contract_version=3,selection_policy='low_fpr_v3',experiment='raw+scapy',
                          selection_file=config['evaluation_files']['validation'])
            synthetic=Path(tmp)/'synthetic.parquet'
            frame=pd.read_parquet(config['training_files']['R'])
            frame['source_dataset']='scapy/fixture'
            frame.to_parquet(synthetic,index=False)
            config['training_files']['S']=str(synthetic)
            config['training_rows']['S']=len(frame)
            model=tree_baseline.train_tree(config,Path(tmp)/'tree')
            done=json.loads((model.parent/'completed.json').read_text())
            self.assertEqual(done['training_rows'],128)
            self.assertIn('selection_score',done['best_validation'])
            self.assertNotIn('threshold',done['best_validation'])
            self.assertEqual(done['parameters']['subsample'],.8)

    def test_v3_combined_residual_supplements_calibrate_export_reload(self):
        import json
        import joblib
        from models.neural import combined
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); names=['numeric__x','missing__x']; source='cic-2017/tiny.csv'
            frame=pd.DataFrame({'numeric__x':[-2.,-1.,1.,2.]*2,'missing__x':[0.]*8,
                'label':[0,0,1,1]*2,'source_dataset':[source]*8,
                'attack_family':['benign','benign','scan','scan']*2,
                'attack_category':['benign','benign','cic:scan','cic:scan']*2})
            files={}
            for split in ('train','selection','calibration','test','unseen_test','aug','scapy'):
                value=frame.iloc[:4].copy() if split in ('aug','scapy') else frame.copy()
                if split=='scapy': value['source_dataset']='scapy/tiny'
                path=root/(split+'.parquet'); value.to_parquet(path,index=False); files[split]=str(path)
            artifact=root/'preprocessor.joblib'; joblib.dump({'fixture':True},artifact)
            manifest=root/'preprocessor.json'; manifest.write_text(json.dumps({'model_features':names,'feature_profile':'reliable_log_bytes'}))
            weights,benign,_=data.training_weights({('CIC-IDS2017',0,'benign'):4,('CIC-IDS2017',1,'scan'):4})
            config=dict(output_dir=str(root/'run'),signature='tiny-comparator-v3',protocol='main',
                feature_profile='reliable_log_bytes',selection_policy='low_fpr_v3',contract_version=3,
                classifier_architecture='residual_mlp',alert_policy='classifier_only',measurement_policy='explicit_profile_v1',
                numeric_clip=None,experiment='raw+scapy+aug',model_features=names,
                training_files={'R':files['train'],'A':files['aug'],'S':files['scapy']},
                training_rows={'R':8,'A':4,'S':4},real_benign_rows=4,
                real_group_weights=weights,benign_source_weights=benign,supplementary_loss_scales={'A':.05,'S':.05},
                evaluation_files={s:files[s] for s in ('selection','calibration','test','unseen_test')},
                selection_file=files['selection'],calibration_file=files['calibration'],evaluation_group='source',
                preprocessor_path=str(artifact),preprocessor_manifest_path=str(manifest),
                tree_settings=dict(max_rounds=2,threads=1,start_available_gib=0,start_disk_gib=0,min_available_gib=0,min_disk_gib=0),
                training_settings=dict(max_epochs=1,novelty_epochs=1,threads=1,minibatch=8,patience=1,seed=43))
            final=combined.run(config)
            detector=inference.load_detector(final)
            self.assertEqual(detector['contract']['experiment'],'raw+scapy+aug')
            self.assertEqual(detector['contract']['classifier_architecture'],'residual_mlp')
            self.assertEqual(detector['contract']['seed'],43)
            self.assertIsNone(detector['contract']['numeric_clip'])
            self.assertIn('calibration.json',detector['contract']['artifact_sha256'])
            self.assertEqual(len(inference.predict_features(frame,detector)),8)


if __name__=='__main__': unittest.main()
