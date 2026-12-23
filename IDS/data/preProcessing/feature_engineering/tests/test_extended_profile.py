import unittest
import numpy as np
import pandas as pd
from data.preProcessing.feature_engineering.pipeline import BASE_NUMERIC, StreamingPreprocessor


class ExtendedProfileTests(unittest.TestCase):
    def test_optional_measurements_are_training_fitted_and_missing_stays_missing(self):
        frame = pd.DataFrame({name: [1., 2.] for name in BASE_NUMERIC})
        frame['protocol'] = 'tcp'
        frame['cic_active_mean'] = [2., 4.]
        p = StreamingPreprocessor(extra_numeric=('cic_active_mean',)).fit(frame)
        names = list(p.get_feature_names_out())
        data = frame.drop(columns='cic_active_mean')
        result = p.transform(data)
        np.testing.assert_array_equal(result[:, names.index('numeric__cic_active_mean')], 0.)
        np.testing.assert_array_equal(result[:, names.index('missing__missingindicator_cic_active_mean')], 1.)
        np.testing.assert_array_equal(p.mean_[-1], 3.)

    def test_metadata_cannot_be_optional_measurements(self):
        frame = pd.DataFrame({name: [1.] for name in BASE_NUMERIC})
        frame['protocol'] = 'tcp'
        with self.assertRaises(ValueError):
            StreamingPreprocessor(extra_numeric=('label',)).fit(frame)


if __name__ == '__main__':
    unittest.main()
