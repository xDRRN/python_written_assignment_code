import pandas as pd
import numpy as np
from typing import Dict
from utils import SQRT2

class TestMapper:
    """
    Maps each test data point to the most suitable selected ideal function.

    For each test point (x, y), the mapper computes the absolute deviation
    between the test value and each selected ideal function. A match is
    accepted if:

        |y_test - y_ideal(x)| <= max_deviation * sqrt(2)

    If multiple ideals satisfy this condition, the one with the smallest
    deviation is selected.
    """

    def __init__(self, test_df: pd.DataFrame, ideal_df: pd.DataFrame,
                 best_matches: Dict[str, str], max_deviations: Dict[str, float]):
        """
        Initializes the TestMapper.
        
        :param test_df: DataFrame containing the test data with columns ["x", "y"].
        :type test_df: pd.DataFrame
        :param ideal_df: DataFrame containing the ideal functions.
        :type ideal_df: pd.DataFrame
        :param best_matches: Mapping of training column names to selected ideal columns.
        :type best_matches: Dict[str, str]
        :param max_deviations: Maximum absolute deviation observed for each selected ideal during training.
        :type max_deviations: Dict[str, float]
        """

        self.test_df = test_df.copy()
        self.ideal_df = ideal_df.copy()
        self.best_matches = best_matches  # training_col -> ideal_col
        # invert to list of ideal columns
        self.selected_ideals = list(set(best_matches.values()))
        self.max_deviations = max_deviations

    def _ideal_value_at(self, ideal_col: str, x_val: float) -> float:
        """
        Computes the interpolated value of an ideal function at a given x.
        Linear interpolation is used to estimate the ideal function value
        at arbitrary x locations.
        
        :param ideal_col: Name of the ideal function column (e.g., "y17").
        :type ideal_col: str
        :param x_val: X-coordinate at which to evaluate the function.
        :type x_val: float
        :return: Interpolated y-value of the ideal function at x_val.
        :rtype: float
        """

        # linear interpolation over ideal x-grid
        xs = self.ideal_df["x"].values
        ys = self.ideal_df[ideal_col].values
        return float(np.interp(x_val, xs, ys))

    def map_all_points(self) -> pd.DataFrame:
        """
        Maps all test points to their closest valid ideal function.
        
        :return: DataFrame containing the mapping results with columns:
            - x : x-coordinate of test point
            - y_test : test y value
            - ideal_col : assigned ideal function column name (or None)
            - ideal_no : numeric index of the ideal function (or None)
            - delta : absolute deviation from the assigned ideal
        :rtype: DataFrame
        """

        rows = []
        for _, r in self.test_df.iterrows():
            x_test = float(r["x"])
            y_test = float(r["y"])

            best_ideal = None
            best_delta = None

            for icol in self.selected_ideals:
                y_ideal = self._ideal_value_at(icol, x_test)
                delta = abs(y_test - y_ideal)
                threshold = self.max_deviations.get(icol, 0.0) * SQRT2

                if delta <= threshold:
                    if (best_delta is None) or (delta < best_delta):
                        best_delta = delta
                        best_ideal = icol

            # ideal_no: extract numeric suffix if column like 'y17' => 17; else None
            ideal_no = None
            if best_ideal is not None:
                try:
                    ideal_no = int(best_ideal.lstrip("y"))
                except Exception:
                    ideal_no = None

            rows.append({
                "x": x_test,
                "y_test": y_test,
                "ideal_col": best_ideal,
                "ideal_no": ideal_no,
                "delta": best_delta if best_delta is not None else None
            })

        return pd.DataFrame(rows)