import os
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing.clean_data import drop_duplicates, handle_missing_values, binarize_labels
from preprocessing.feature_engineering import add_interaction_features
from preprocessing.normalize import get_feature_columns
from evaluation.metrics import compute_metrics
from evaluation.confusion_matrix import compute_cm_stats
from utils.helpers import validate_dataframe, split_features_labels, to_serializable


def _make_df(n=20, with_label=True):
    np.random.seed(42)
    df = pd.DataFrame({
        "duration":  np.random.randint(0, 100, n).astype(float),
        "src_bytes": np.random.randint(0, 5000, n).astype(float),
        "dst_bytes": np.random.randint(0, 5000, n).astype(float),
        "count":     np.random.randint(1, 200, n).astype(float),
        "srv_count": np.random.randint(1, 200, n).astype(float),
        "serror_rate": np.random.uniform(0, 1, n),
        "rerror_rate": np.random.uniform(0, 1, n),
        "protocol_type": np.random.choice(["tcp", "udp", "icmp"], n),
        "service":       np.random.choice(["http", "ftp", "smtp"], n),
        "flag":          np.random.choice(["SF", "S0", "REJ"], n),
    })
    if with_label:
        df["label"] = np.random.choice(["normal", "attack"], n)
    return df


class TestCleanData(unittest.TestCase):
    def test_drop_duplicates(self):
        df = _make_df(10)
        df = pd.concat([df, df], ignore_index=True)
        result = drop_duplicates(df)
        self.assertEqual(len(result), 10)

    def test_handle_missing_values(self):
        df = _make_df(10)
        df.loc[0, "duration"] = np.nan
        result = handle_missing_values(df)
        self.assertFalse(result.isnull().any().any())

    def test_binarize_labels(self):
        df = _make_df(10)
        result = binarize_labels(df)
        self.assertTrue(set(result["label"].unique()).issubset({0, 1}))


class TestFeatureEngineering(unittest.TestCase):
    def test_interaction_features(self):
        df = _make_df(10)
        result = add_interaction_features(df)
        self.assertIn("bytes_ratio", result.columns)
        self.assertIn("count_diff", result.columns)
        self.assertIn("total_error_rate", result.columns)


class TestNormalize(unittest.TestCase):
    def test_get_feature_columns_excludes_label(self):
        df = _make_df(5)
        df["label"] = 0
        cols = get_feature_columns(df)
        self.assertNotIn("label", cols)


class TestMetrics(unittest.TestCase):
    def test_compute_metrics_perfect(self):
        y = np.array([0, 1, 0, 1])
        m = compute_metrics(y, y, y.astype(float))
        self.assertAlmostEqual(m["accuracy"],  1.0)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"],    1.0)
        self.assertAlmostEqual(m["f1"],        1.0)

    def test_compute_metrics_all_wrong(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        m = compute_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["accuracy"], 0.0)


class TestConfusionMatrix(unittest.TestCase):
    def test_cm_stats(self):
        import numpy as np
        cm = np.array([[50, 5], [2, 43]])
        stats = compute_cm_stats(cm)
        self.assertEqual(stats["TP"], 43)
        self.assertEqual(stats["TN"], 50)
        self.assertEqual(stats["FP"], 5)
        self.assertEqual(stats["FN"], 2)


class TestHelpers(unittest.TestCase):
    def test_validate_dataframe_pass(self):
        df = _make_df(5)
        self.assertTrue(validate_dataframe(df, ["duration", "src_bytes"]))

    def test_validate_dataframe_fail(self):
        df = _make_df(5)
        self.assertFalse(validate_dataframe(df, ["nonexistent_col"]))

    def test_split_features_labels(self):
        df = _make_df(5)
        df["label"] = 0
        X, y = split_features_labels(df, target="label")
        self.assertNotIn("label", X.columns)
        self.assertIsNotNone(y)

    def test_to_serializable(self):
        self.assertIsInstance(to_serializable(np.int64(5)), int)
        self.assertIsInstance(to_serializable(np.float32(3.14)), float)
        self.assertIsInstance(to_serializable(np.array([1, 2])), list)


if __name__ == "__main__":
    unittest.main()
