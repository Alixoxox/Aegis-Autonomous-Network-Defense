"""Independent selection/calibration policies, tiny real optimizer/export checks."""
import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from models.neural import training, data, combined
from models.neural.inference import load_detector, predict_features


class PolicyV3Tests(unittest.TestCase):
    def test_selection_ignores_one_class_groups_and_has_no_cutoff(self):
        result=training.selection_statistics([0,1,0,0],[-2,2,5,6],['both','both','benign','benign'])
        self.assertEqual(result['selection_score'],1.)
        self.assertEqual(result['omitted_sources'],['benign'])
        self.assertNotIn('threshold',result)
        with self.assertRaisesRegex(ValueError,'at least one source'):
            training.selection_statistics([0,0],[1,2],['a','a'])
        better={**result,'selection_log_loss':.1}
        worse={**result,'selection_score':.5,'selection_log_loss':.01}
        self.assertEqual(combined.choose_backend({'mlp':better,'xgboost':worse}),'mlp')
        with self.assertRaisesRegex(ValueError,'FPR budget'):
            combined.choose_backend({'mlp':better,'xgboost':{**better,'selection_fpr':.05}})

    def test_tiny_combined_v3_train_calibrate_export_and_integrity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); source='cic-2017/smoke.csv'
            names=['numeric__x','missing__x']
            frame=pd.DataFrame({'numeric__x':[-2.,-1.,1.,2.]*2,'missing__x':[0.]*8,
                'label':[0,0,1,1]*2,'source_dataset':[source]*8,
                'attack_family':['benign','benign','scan','scan']*2,
                'attack_category':['benign','benign','cic:scan','cic:scan']*2})
            files={}
            for split in ('train','selection','calibration','test','unseen_test','aug','scapy'):
                value=frame.iloc[:4].copy() if split in ('aug','scapy') else frame.copy()
                if split=='scapy': value['source_dataset']='scapy/smoke'
                path=root/(split+'.parquet'); value.to_parquet(path,index=False); files[split]=str(path)
            artifact=root/'preprocessor.joblib'; joblib.dump({'fixture':True},artifact)
            manifest=root/'preprocessor.json'; manifest.write_text(json.dumps({'model_features':names}))
            counts={(data.source_group(source),0,'benign'):4,(data.source_group(source),1,'scan'):4}
            weights,benign,audit=data.training_weights(counts)
            config=dict(output_dir=str(root/'run'),signature='tiny-v3',protocol='main',
                selection_policy='low_fpr_v3',contract_version=3,alert_policy='classifier_only',
                measurement_policy='explicit_profile_v1',numeric_clip=10.,model_features=names,
                training_files={'R':files['train'],'A':files['aug'],'S':files['scapy']},
                training_rows={'R':8,'A':4,'S':4},real_benign_rows=4,
                real_group_weights=weights,benign_source_weights=benign,
                supplementary_loss_scales={'A':.05,'S':.05},
                evaluation_files={s:files[s] for s in ('selection','calibration','test','unseen_test')},
                selection_file=files['selection'],calibration_file=files['calibration'],evaluation_group='source',
                preprocessor_path=str(artifact),preprocessor_manifest_path=str(manifest),
                training_settings=dict(max_epochs=1,novelty_epochs=1,threads=1,minibatch=8,patience=1))
            training.train_novelty(config)
            training.train_experiment(config,'raw+scapy+aug')
            with self.assertRaisesRegex(ValueError,'explicit frozen calibration'):
                training.evaluate_experiment(config,'raw+scapy+aug')
            calibrated=training.calibrate_frozen(config,'raw+scapy+aug')
            self.assertEqual(calibrated['thresholds']['0.01'],calibrated['threshold'])
            self.assertEqual(training.calibrate_frozen(config,'raw+scapy+aug'),calibrated)
            result=training.evaluate_experiment(config,'raw+scapy+aug')
            self.assertEqual(set(result),{'selection','calibration','test','unseen_test'})
            bundle=load_detector(training._directory(config,'raw+scapy+aug')/'bundle')
            self.assertIn('calibration.json',bundle['contract']['artifact_sha256'])
            np.testing.assert_array_equal(predict_features(frame,bundle).label,
                predict_features(frame,load_detector(bundle['folder'])).label)
            # Reporting must consume the saved calibration cutoff, never refit selection.
            from models.neural import reporting
            with unittest.mock.patch.object(reporting,'_threshold',side_effect=AssertionError('must not recalibrate')):
                alternate=reporting._alternate_point(training._directory(config,'raw+scapy+aug'),config,result)
            self.assertEqual(alternate['status'],'available')
            self.assertEqual(alternate['threshold'],calibrated['thresholds']['0.001'])
            history=pd.read_csv(training._directory(config,'raw+scapy+aug')/'history.csv')
            self.assertGreater(history.mean_weight.iloc[0],0)
            self.assertTrue(0<=history.gradient_clip_fraction.iloc[0]<=1)
            # The comparator must support the same supplements and residual architecture.
            comparator_manifest=root/'comparator-preprocessor.json'
            comparator_manifest.write_text(json.dumps({'model_features':names,'feature_profile':'reliable_log_bytes'}))
            comparator={**config,'output_dir':str(root/'compare'),'feature_profile':'reliable_log_bytes',
                'preprocessor_manifest_path':str(comparator_manifest),'classifier_architecture':'residual_mlp',
                'experiment':'raw+scapy+aug','numeric_clip':None,
                'tree_settings':dict(max_rounds=2,patience=2,threads=1,start_available_gib=0.,
                    start_disk_gib=0.,min_available_gib=0.,min_disk_gib=0.)}
            exported=combined.run(comparator)
            reloaded=load_detector(exported)
            self.assertEqual(reloaded['contract']['classifier_architecture'],'residual_mlp')
            self.assertEqual(reloaded['contract']['experiment'],'raw+scapy+aug')
            self.assertIsNone(reloaded['contract']['numeric_clip'])
            self.assertEqual(reloaded['contract']['classifier_backend'],'mlp')
            scores=training._directory(config,'raw+scapy+aug')/'test_scores.npy'
            with scores.open('ab') as stream: stream.write(b'changed')
            with self.assertRaisesRegex(ValueError,'identity changed'):
                training.evaluate_experiment(config,'raw+scapy+aug')
            signature=training._signature(config)
            frame.iloc[::-1].to_parquet(files['calibration'],index=False)
            self.assertEqual(training._signature(config),signature)
            with self.assertRaisesRegex(ValueError,'provenance changed'):
                training.calibrate_frozen(config,'raw+scapy+aug')

    def test_v3_combined_honors_xgboost_winner_export_gbtree_and_score_candidate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); source='cic-2017/smoke.csv'
            names=['numeric__x','missing__x']
            frame=pd.DataFrame({'numeric__x':[-2.,-1.,1.,2.]*2,'missing__x':[0.]*8,
                'label':[0,0,1,1]*2,'source_dataset':[source]*8,
                'attack_family':['benign','benign','scan','scan']*2,
                'attack_category':['benign','benign','cic:scan','cic:scan']*2})
            files={}
            for split in ('train','selection','calibration','test','unseen_test'):
                path=root/(split+'.parquet'); frame.to_parquet(path,index=False); files[split]=str(path)
            artifact=root/'preprocessor.joblib'; joblib.dump({'fixture':True},artifact)
            manifest=root/'preprocessor.json'; manifest.write_text(json.dumps({'model_features':names,'feature_profile':'reliable_log_bytes'}))
            counts={(data.source_group(source),0,'benign'):4,(data.source_group(source),1,'scan'):4}
            weights,benign,_=data.training_weights(counts)
            config=dict(output_dir=str(root/'run'),signature='tiny-xgb-v3',protocol='main',
                feature_profile='reliable_log_bytes',selection_policy='low_fpr_v3',contract_version=3,
                alert_policy='classifier_only',measurement_policy='explicit_profile_v1',
                numeric_clip=None,experiment='raw',model_features=names,
                training_files={'R':files['train']},training_rows={'R':8},real_benign_rows=4,
                real_group_weights=weights,benign_source_weights=benign,
                evaluation_files={s:files[s] for s in ('selection','calibration','test','unseen_test')},
                selection_file=files['selection'],calibration_file=files['calibration'],evaluation_group='source',
                preprocessor_path=str(artifact),preprocessor_manifest_path=str(manifest),
                tree_settings=dict(max_rounds=2,patience=2,threads=1,start_available_gib=0.,
                    start_disk_gib=0.,min_available_gib=0.,min_disk_gib=0.),
                training_settings=dict(max_epochs=1,novelty_epochs=1,threads=1,minibatch=8,patience=1))
            from unittest.mock import patch
            orig_val=combined._validation
            def force_xgb_win(cfg,backend,tree_path,sig):
                res=orig_val(cfg,backend,tree_path,sig)
                if backend=='mlp':
                    res={**res,'selection_score':0.2,'selection_log_loss':0.9}
                    training._json(Path(cfg['output_dir'])/'candidates'/'mlp'/'selection_metrics.json',dict(signature=f'{sig}:mlp',**res))
                else:
                    res={**res,'selection_score':1.0,'selection_log_loss':0.1}
                    p=Path(cfg['output_dir'])/'candidates'/'xgboost'/'selection_metrics.json'
                    saved=json.loads(p.read_text(encoding='utf-8'))
                    saved.update(selection_score=1.0,selection_log_loss=0.1)
                    training._json(p,saved)
                return res
            with patch.object(combined,'_validation',side_effect=force_xgb_win):
                exported=combined.run(config)
            det=load_detector(exported)
            self.assertEqual(det['contract']['classifier_backend'],'xgboost')
            self.assertEqual(det['contract']['classifier_architecture'],'gbtree')
            sel=json.loads((Path(config['output_dir'])/'selection.json').read_text(encoding='utf-8'))
            self.assertEqual(sel['classifier_backend'],'xgboost')
            self.assertEqual(sel['comparator_winner'],'xgboost')
            # Verify score_candidate reads selection.* cleanly on the losing candidate after fixing its metrics.
            mlp_cand=Path(config['output_dir'])/'candidates'/'mlp'
            mlp_marker=json.loads((mlp_cand/'selection.json').read_text(encoding='utf-8'))
            mlp_vals=np.load(mlp_cand/'selection.npy',mmap_mode='r')
            mlp_real=training.selection_statistics(mlp_vals['label'],mlp_vals['score'],mlp_vals['dataset'],0.01)
            del mlp_vals
            training._json(mlp_cand/'selection_metrics.json',dict(signature=mlp_marker['signature'],**mlp_real))
            cand_dir=combined.score_candidate(config,'mlp')
            self.assertTrue((cand_dir/'test_metrics.json').exists())


if __name__=='__main__': unittest.main()
