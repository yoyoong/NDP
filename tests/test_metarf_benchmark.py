"""MetaRF integration and observation-selection guarantees."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmark.models.metarf.yield_prediction import descriptors, train_predictor
from benchmark.util import YieldData, load_index_data, read_index_split
from benchmark.yield_prediction_finetune_benchmark import select_observations
from src.util.artifacts import ROOT


class MetaRFBenchmarkTests(unittest.TestCase):
    def test_real_bh_dft_covers_both_ood_stages(self):
        path = ROOT / 'data/buchwald_hartwig_ahneman/OOD_split_reactants/Halide_Br/split.json'
        if not path.is_file():
            self.skipTest('NDP BH OOD split unavailable')
        _, stages = load_index_data(path)
        for stage, n in [('train', 2636), ('test', 1319)]:
            features, groups = descriptors(stages[stage].reactions)
            self.assertEqual(features.shape, (n, 120))
            self.assertEqual(len(set(groups)), 22)
            self.assertTrue(np.isfinite(features).all())

    def test_sampling_is_label_free_nested_and_excludes_repeated_rows(self):
        x = np.random.default_rng(3).normal(size=(20, 8))
        for method in ('random', 'tsne-ks'):
            indices = select_observations(x, 6, method=method, seed=42)
            np.testing.assert_array_equal(indices, select_observations(x, 6, method=method, seed=42))
            self.assertEqual(len(set(indices)), 6)
            self.assertEqual(len(set(indices[:2]) & set(indices[2:])), 0)
            with self.assertRaises(ValueError):
                select_observations(x, 20, method=method, seed=42)

    def test_forest_and_head_train_and_reload_then_adapt_independently(self):
        import pandas as pd
        from benchmark.models.metarf.yield_prediction import create_predictor
        path = ROOT / 'benchmark/data/Buchwald-Hartwig_Ahneman/split_70_30_random_5.json'
        if not path.is_file():
            self.skipTest('BH benchmark split unavailable')
        _, stages = load_index_data(path, run_name='70_30_Random1')
        train = stages['train']
        subset = YieldData(train.path, train.frame.iloc[:24].copy(), train.reactions[:24], train.labels[:24], train.yield_units)
        with tempfile.TemporaryDirectory(dir=ROOT / 'outputs/validation') as temp:
            predictor = train_predictor(ROOT / 'benchmark/models/metarf', subset, device='cpu', batch_size=16,
                output_dir=Path(temp) / 'model', epochs=1, train_batch_size=4, seed=2, split_identity='test')
            original = predictor.predict(train.reactions[24:28])
            loaded = create_predictor(Path(temp) / 'model', None, device='cpu', batch_size=16)
            np.testing.assert_array_equal(original, loaded.predict(train.reactions[24:28]))
            adapted = predictor.adapt(train.reactions[28:30], train.labels[28:30])
            np.testing.assert_array_equal(original, predictor.predict(train.reactions[24:28]))
            self.assertFalse(np.array_equal(original, adapted.predict(train.reactions[24:28])))


if __name__ == '__main__':
    unittest.main()
