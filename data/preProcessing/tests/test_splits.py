"""Split rules operate on sources, global days and equal model observations."""
import unittest

import pandas as pd

from data.preProcessing.utils import splits
from data.preProcessing.feature_engineering.pipeline import BASE_NUMERIC


class SplitTests(unittest.TestCase):
    def test_recovery_development_covers_uwf_and_ton_without_label_dependence(self):
        frame = pd.DataFrame({'source_dataset': ['UWF-ZeekData/UWF-ZeekData24',
            'UWF-ZeekData/UWF-ZeekDataFall24-2', 'processed_network_dataset/1',
            'processed_network_dataset/23'], 'label': [0, 1, 0, 1],
            'timestamp': ['2024-01-01T12:00Z', '2024-01-01T12:00Z',
                          '2019-04-25T12:00Z', '2019-04-26T12:00Z'], 'duration': 1.})
        day_map = splits.build_ton_day_map({f'2019-04-{day:02}': 100 for day in range(24,30)}, policy='coverage_v4')
        self.assertEqual(day_map['2019-04-24'], 'train')
        self.assertEqual(day_map['2019-04-27'], 'test')
        roles = splits.split_development(frame, pd.Series('validation', index=frame.index), day_map, policy='coverage_v4')
        self.assertEqual(roles.tolist(), ['selection','calibration','selection','calibration'])
        frame['label'] = 1-frame['label']
        pd.testing.assert_series_equal(roles, splits.split_development(frame,
            pd.Series('validation', index=frame.index), day_map, policy='coverage_v4'))
        self.assertEqual(splits.split_provenance(policy='coverage_v4')['version'], 'coverage_v4')

    def test_recovery_ton_requires_both_development_days(self):
        with self.assertRaisesRegex(ValueError, 'April 25 and April 26'):
            splits.build_ton_day_map({'2019-04-24': 10, '2019-04-26': 10, '2019-04-27': 10}, policy='coverage_v4')

    def test_recovery_ton_selection_calibration_boundary_embargo(self):
        days = {f'2019-04-{day:02}':100 for day in range(24,28)}
        day_map = splits.build_ton_day_map(days, policy='coverage_v4')
        frame = pd.DataFrame({'source_dataset': ['processed_network_dataset/1']*3,
            'label': 0, 'timestamp':['2019-04-25T23:59Z','2019-04-26T00:01Z','2019-04-26T12:00Z'],
            'duration': 120.})
        roles = splits.split_development(frame, splits.assign_splits(frame, day_map), day_map, policy='coverage_v4')
        self.assertEqual(roles.tolist(), ['quarantine','quarantine','calibration'])

    def test_development_grouping_is_label_independent_and_preserves_capture(self):
        frame=pd.DataFrame({'source_dataset':['cic-2018/export-a/16-02-2018.csv',
                                             'cic-2018/export-b/16-02-2018.csv'],
                            'label':[0,1]})
        roles=splits.split_development(frame,pd.Series(['validation','validation']))
        self.assertEqual(roles.iloc[0],roles.iloc[1])
        swapped=frame.copy();swapped['label']=[1,0]
        pd.testing.assert_series_equal(roles,splits.split_development(swapped,pd.Series(['validation','validation'])))
        reversed_frame=frame.iloc[::-1]
        pd.testing.assert_series_equal(roles,splits.split_development(reversed_frame,pd.Series('validation',index=reversed_frame.index)).sort_index())

    def test_source_rules(self):
        sources = [
            'cic-2017/Monday-WorkingHours.csv', 'cic-2017/Thursday-Web.csv',
            'cic-2017/Friday-DDos.csv', 'cic-2017/Friday-Morning.csv',
            'cic-2018/Friday-16-02-2018.csv', 'cic-2018/Wednesday-21-02-2018.csv',
            'cic-2018/Wednesday-28-02-2018.csv', 'cic-2018/Thursday-01-03-2018.csv',
            'cic-2018/Thuesday-20-02-2018.csv', 'UWF-ZeekData/UWF-ZeekDataFall22',
            'UWF-ZeekData/UWF-ZeekData24', 'UWF-ZeekData/UWF-HostData25',
            'UWF-ZeekData/UWF-ZeekDataSum25-2', 'UWF-ZeekData/mystery',
            'unsw-nb15-[Orgional-2015]', 'usnw-nb15-[CIC-Version-Update-2024]/out.csv',
            'DAPT2020/day8', 'LITNET2020_attackers_only/file', 'PDMFC/file', 'mystery',
        ]
        frame = pd.DataFrame({'source_dataset': sources, 'label': 0})
        self.assertEqual(splits.assign_splits(frame).tolist(), [
            'train', 'train', 'diagnostic', 'diagnostic', 'validation', 'validation',
            'diagnostic', 'diagnostic', 'train', 'train', 'validation', 'diagnostic',
            'diagnostic', 'quarantine', 'train', 'train', 'train', 'excluded',
            'external_test', 'quarantine'])

    def test_ton_census_all_shards_and_boundary_embargo(self):
        chunks = [pd.DataFrame({'source_dataset': 'processed_network_dataset/shard1',
                                'timestamp': pd.date_range('2020-01-01', periods=7, tz='UTC')}),
                  pd.DataFrame({'source_dataset': 'processed_network_dataset/shard23',
                                'timestamp': pd.date_range('2020-01-08', periods=3, tz='UTC')})]
        days = splits.census_ton_days(chunks)
        day_map = splits.build_ton_day_map(days)
        self.assertEqual(list(day_map.values()), ['train'] * 7 + ['validation'] + ['test'] * 2)
        frame = pd.DataFrame({'source_dataset': ['processed_network_dataset/1'] * 4,
                              'timestamp': ['2020-01-07T12:00Z', '2020-01-07T23:59Z',
                                            '2020-01-08T00:01Z', '2020-01-09T12:00Z'],
                              'duration': [1, 120, 1, 1], 'label': 0})
        self.assertEqual(splits.assign_splits(frame, day_map).tolist(),
                         ['train', 'quarantine', 'quarantine', 'test'])

    def test_hikari_equal_observations_ignore_year_labels_ips(self):
        frame = pd.DataFrame({col: [1., 1., 2.] for col in BASE_NUMERIC})
        frame['protocol'] = 'tcp'
        frame['source_dataset'] = ['HIKARI2021/a', 'HIKARI2022/b', 'HIKARI2022/c']
        frame['label'] = [0, 1, 1]
        frame['src_ip'] = ['1.1.1.1', '2.2.2.2', '3.3.3.3']
        keys = splits.canonical_observation_groups(frame)
        self.assertEqual(keys.iloc[0], keys.iloc[1])
        self.assertNotEqual(keys.iloc[0], keys.iloc[2])
        assigned = splits.assign_splits(frame)
        self.assertEqual(assigned.iloc[0], assigned.iloc[1])
        self.assertEqual(assigned.tolist(), splits.assign_splits(frame.iloc[::-1]).iloc[::-1].tolist())

    def test_family_aliases_and_ambiguous_mitre(self):
        frame = pd.DataFrame({'source_dataset': ['HIKARI2022/a', 'scapy/generated',
                                                  'DAPT2020/x', 'DAPT2020/x', 'DAPT2020/x'],
                              'label': [1, 1, 1, 0, 0],
                              'attack_category': ['hikari:bruteforce_xml', 'ssh_patator',
                                                  'mitre:initial_access;mitre:credential_access', '', ''],
                              'family_benign_reserved': [False, False, False, True, False]})
        # Explicit numeric observations are sufficient for this minimal fixture.
        frame['value'] = 1.
        assigned = splits.assign_splits(frame, protocol='family', observation_columns=['value'])
        self.assertEqual(assigned.tolist(), ['family_test', 'excluded', 'quarantine',
                                             'family_test', 'train'])
        self.assertEqual(splits.assign_splits(frame, observation_columns=['value']).iloc[1], 'train')

    def test_unknown_labels_quarantined(self):
        frame = pd.DataFrame({'source_dataset': ['DAPT2020/x'] * 3, 'label': [0, 1, None]})
        self.assertEqual(splits.assign_splits(frame).tolist(), ['train', 'train', 'quarantine'])

    def test_family_holdout_preserves_excluded_external_and_unknown_roles(self):
        frame = pd.DataFrame({
            'source_dataset': ['LITNET2020_attackers_only/x', 'mystery/x', 'PDMFC/x',
                               'DAPT2020/generated', 'scapy/generated', 'DAPT2020/real'],
            'label': 1, 'attack_category': 'ssh_patator',
            'is_synthetic': [False, False, False, True, True, False]})
        self.assertEqual(splits.assign_splits(frame, protocol='credentials_holdout').tolist(),
                         ['excluded', 'quarantine', 'external_test', 'excluded', 'excluded', 'family_test'])


    def test_cic2018_20feb_zero_payload_quarantine(self):
        source = 'cic-2018/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv'
        frame = pd.DataFrame({
            'source_dataset': [source] * 4,
            'label': [1, 1, 0, 0],
            'fwd_bytes': [0, 500, 0, 100],
            'bwd_bytes': [0, 0, 0, 200]
        })
        assigned = splits.assign_splits(frame)
        self.assertEqual(assigned.tolist(), ['quarantine', 'train', 'train', 'train'])


if __name__ == '__main__':
    unittest.main()
