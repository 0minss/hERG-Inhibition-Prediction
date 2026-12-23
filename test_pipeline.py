"""Input and submission contracts using synthetic rows only."""
import unittest
import numpy as np
import pandas as pd
from src.dataset import clean_feature_columns, feature_columns, make_submission


class PipelineTests(unittest.TestCase):
    def test_no_target_or_identifier(self):
        table = pd.DataFrame(columns=["smiles", "id", "hERG_inhibition", "MolWt"])
        self.assertEqual(feature_columns(table, {"project": {}}), ["MolWt"])

    def test_drop_unusable_columns(self):
        df = pd.DataFrame({"constant": [1, 1], "bad": [np.nan, 0], "kept": [1, 2]})
        self.assertEqual(clean_feature_columns(df, list(df)), ["kept"])

    def test_rare_bits(self):
        df = pd.DataFrame({"morgan_r2_bit_4": [1, 0, 0], "x": [2, 1, 0]})
        self.assertEqual(clean_feature_columns(df, list(df), min_morgan_count=2), ["x"])

    def test_order_and_range(self):
        result = make_submission(pd.Series(["B", "A"]), np.array([-2, 101]), "hERG_inhibition")
        self.assertEqual(result.id.tolist(), ["B", "A"])
        self.assertEqual(result.hERG_inhibition.tolist(), [-2, 101])

    def test_invalid_output(self):
        for values in ([1, 2], [np.nan], [np.inf]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                make_submission(pd.Series(["A"]), np.array(values), "hERG_inhibition")


if __name__ == "__main__":
    unittest.main()
