from pathlib import Path
import tempfile
import unittest

import pandas as pd

from experiments.random_ablation import make_config
from src.data import create_data_split
from src.utils import load_config


class AblationSplitTests(unittest.TestCase):
    def test_experiments_preserve_the_explicit_decimal_outer_splits(self):
        base = load_config(Path(__file__).resolve().parents[1] / 'configs/rdnp_random.yaml')
        frame = pd.DataFrame({'task_id': ['structural_task'] * 3955})
        with tempfile.TemporaryDirectory() as directory:
            for ratios in ([.7, 0, .3], [.5, 0, .5], [.3, 0, .7], [.2, 0, .8],
                           [.1, 0, .9], [.05, 0, .95], [.025, 0, .975]):
                with self.subTest(ratios=ratios):
                    config = make_config(base, {'id': 'check', 'ratio': ratios[0]}, Path(directory))
                    self.assertEqual(config['data']['split_ratios'], ratios)
                    actual = create_data_split(frame, config)
                    expected = create_data_split(frame, {
                        'seed': base['seed'], 'data': {'split_method': 'random', 'split_ratios': ratios},
                    })
                    self.assertEqual(actual.row_indices, expected.row_indices)
                    self.assertFalse(config['data']['use_context'])
                    self.assertIs(config['evaluation']['finetune'], False)


if __name__ == '__main__':
    unittest.main()
