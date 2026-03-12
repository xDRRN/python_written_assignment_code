from pathlib import Path
from db import DatabaseHandler
from loader import TrainingLoader, IdealLoader, TestLoader
from selector import FunctionSelector
from mapper import TestMapper
from visualiser import Visualiser
from utils import DATA_DIR
import pandas as pd

def main():
    print("Pipeline start")

    db = DatabaseHandler("functions.db")
    db.create_tables()
    print("DB ready")

    train_path = DATA_DIR / "train.csv"
    ideal_path = DATA_DIR / "ideal.csv"
    test_path = DATA_DIR / "test.csv"

    print("Loading CSVs...")
    train_df = TrainingLoader(train_path).load()
    ideal_df = IdealLoader(ideal_path).load()
    test_df = TestLoader(test_path).load()

    db.insert_training_data(train_df)
    db.insert_ideal_data(ideal_df)
    print("Inserted training and ideal data into DB")

    selector = FunctionSelector(train_df, ideal_df)
    best_matches, max_deviations = selector.select_best_ideals()
    print("Best matches (training_col -> ideal_col):", best_matches)
    print("Max deviations for chosen ideals:", max_deviations)

    mapper = TestMapper(test_df, ideal_df, best_matches, max_deviations)
    results_df = mapper.map_all_points()
    db.insert_mapping_results(results_df)
    print("Mapped test points and stored mapping results")

    viz = Visualiser(train_df, ideal_df, results_df, best_matches)
    viz.create_plot("plot.html")
    print("Visualisation saved to plot.html")

    print("Pipeline finished")

if __name__ == "__main__":
    main()