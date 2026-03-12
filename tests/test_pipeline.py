import unittest
import tempfile
import shutil
import os
import sys
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC_PATH = os.path.join(PROJECT_ROOT, 'src')
sys.path.insert(0, SRC_PATH)

from loader import TrainingLoader, IdealLoader, TestLoader
from db import DatabaseHandler
from selector import FunctionSelector
from mapper import TestMapper


class TestPipeline(unittest.TestCase):

    def setUp(self):
        """Create isolated temp data folder + temp database for each test."""
        self.tmp_root = tempfile.mkdtemp()

        # --- Temp data directory ---
        self.data_dir = os.path.join(self.tmp_root, "data")
        os.makedirs(self.data_dir)

        # --- Temp database ---
        self.db_path = os.path.join(self.tmp_root, "test.db")
        self.db = DatabaseHandler(self.db_path)
        self.db.create_tables()

    def tearDown(self):
        # IMPORTANT: release SQLite file lock on Windows
        self.db.engine.dispose()
        shutil.rmtree(self.tmp_root)

    # ---------------------------------------------------------
    # TEST 1 — TRAINING CSV → DATABASE
    # ---------------------------------------------------------
    def test_training_loader_and_db_insert(self):
        df = pd.DataFrame({
            "x": [0., 1., 2.],
            "y1": [1.1, 1.2, 1.3],
            "y2": [2.1, 2.2, 2.3],
            "y3": [3.1, 3.2, 3.3],
            "y4": [4.1, 4.2, 4.3],
        })

        train_path = os.path.join(self.data_dir, "train.csv")
        df.to_csv(train_path, index=False)

        loader = TrainingLoader(train_path)  # ✅ PASS FULL PATH
        train_df = loader.load()

        self.db.insert_training_data(train_df)

        loaded = pd.read_sql("training", self.db.engine)

        self.assertEqual(len(loaded), 3)
        self.assertListEqual(
            sorted(loaded.columns.tolist()),
            ["id", "x", "y1", "y2", "y3", "y4"]
        )
        self.assertAlmostEqual(loaded.loc[2, "y3"], 3.3)

    # ---------------------------------------------------------
    # TEST 2 — IDEAL CSV → DATABASE (50 FUNCTIONS)
    # ---------------------------------------------------------
    def test_ideal_loader_and_db_insert(self):
        n = 3
        data = {"x": list(range(n))}
        for i in range(1, 51):
            data[f"y{i}"] = [i * j for j in range(n)]

        ideal_path = os.path.join(self.data_dir, "ideal.csv")
        pd.DataFrame(data).to_csv(ideal_path, index=False)

        loader = IdealLoader(ideal_path)  # ✅ PASS FULL PATH
        ideal_df = loader.load()
        self.db.insert_ideal_data(ideal_df)

        loaded = pd.read_sql("ideal", self.db.engine)

        self.assertEqual(len(loaded.columns), 52)  # id + x + y1..y50
        self.assertEqual(len(loaded), 3)
        self.assertEqual(loaded.loc[2, "y20"], 40)

    # ---------------------------------------------------------
    # TEST 3 — FULL PIPELINE (SELECTOR + MAPPER)
    # ---------------------------------------------------------
    def test_full_mapping_pipeline(self):

        # --- Training: y1 = x, others zero ---
        train = pd.DataFrame({
            "x": [0., 1., 2.],
            "y1": [0., 1., 2.],
            "y2": [0., 0., 0.],
            "y3": [0., 0., 0.],
            "y4": [0., 0., 0.],
        })
        train_path = os.path.join(self.data_dir, "train.csv")
        train.to_csv(train_path, index=False)

        # --- Ideal: y1 = x, others zero ---
        n = 3
        ideal = {"x": [0, 1, 2]}
        for i in range(1, 51):
            if i == 1:
                ideal[f"y{i}"] = [0., 1., 2.]   # perfect match
            else:
                ideal[f"y{i}"] = [1000., 1000., 1000.]  # impossible to match


        ideal_path = os.path.join(self.data_dir, "ideal.csv")
        pd.DataFrame(ideal).to_csv(ideal_path, index=False)

        # --- Test points exactly on y = x ---
        test_path = os.path.join(self.data_dir, "test.csv")
        pd.DataFrame({
            "x": [0., 2.],
            "y": [0., 2.]
        }).to_csv(test_path, index=False)

        # --- Load CSVs ---
        train_loader = TrainingLoader(train_path)   # ✅ FULL PATH
        ideal_loader = IdealLoader(ideal_path)
        test_loader = TestLoader(test_path)

        train_df = train_loader.load()
        ideal_df = ideal_loader.load()
        test_df = test_loader.load()

        # --- Insert into DB ---
        self.db.insert_training_data(train_df)
        self.db.insert_ideal_data(ideal_df)

        # --- Selection ---
        selector = FunctionSelector(train_df, ideal_df)
        best_matches, max_devs = selector.select_best_ideals()

        # --- Mapping ---
        mapper = TestMapper(test_df, ideal_df, best_matches, max_devs)
        results = mapper.map_all_points()

        # --- Assertions ---
        self.assertEqual(len(results), 2)

        for _, row in results.iterrows():
            self.assertEqual(row["ideal_no"], 1)
            self.assertAlmostEqual(row["delta"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
