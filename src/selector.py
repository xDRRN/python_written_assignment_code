import numpy as np
import pandas as pd
from typing import Dict, Tuple, List

class FunctionSelector:
    """
    Selects the best-matching ideal functions for each training curve.

    The selection is based on minimizing the SSE (sum of squared errors)
    between each training function and all ideal functions. A greedy
    minimum-cost assignment is used to ensure that all four training
    functions are assigned to distinct ideal functions.
    """
    def __init__(self, train_df: pd.DataFrame, ideal_df: pd.DataFrame):
        """
        Initializes the selector with training and ideal datasets.
        
        :param train_df: DataFrame containing training data (x, y1..y4).
        :type train_df: pd.DataFrame
        :param ideal_df: DataFrame containing ideal function data (x, y1..y50).
        :type ideal_df: pd.DataFrame
        """
        self.train_df = train_df.copy()
        self.ideal_df = ideal_df.copy()
        # detect ideal columns
        self.ideal_cols = [c for c in ideal_df.columns if c != "x"]

    def _sse(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Computes the sum of squared errors between two arrays.
        
        :param a: First data array.
        :type a: np.ndarray
        :param b: Second data array.
        :type b: np.ndarray
        :return: Sum of squared differences between a and b.
        :rtype: float
        """
        return float(np.sum((a - b) ** 2))

    def select_best_ideals(self) -> Tuple[Dict[str, str], Dict[str, float]]:
        """
        Selects the best-matching ideal function for each training function.

        The selection minimizes the sum of squared errors and ensures that
        each training function is paired with a distinct ideal function.

        :return: best_matches: mapping from training column name (e.g., 'y1') to ideal column name (e.g., 'y17')
        :rtype: Tuple[Dict[str, str]
        :return: max_deviations: mapping from ideal column name to the maximum absolute deviation observed for the matched pair
        :rtype: Dict[str, float]]
        """
        # Build cost matrix: rows = training y1..y4, cols = ideal y1..y50
        train_cols = [c for c in self.train_df.columns if c != "x"]
        costs = {}
        for tcol in train_cols:
            tvals = self.train_df[tcol].values
            costs[tcol] = {}
            for icol in self.ideal_cols:
                ivals = np.interp(self.train_df["x"].values,
                                  self.ideal_df["x"].values,
                                  self.ideal_df[icol].values)
                costs[tcol][icol] = self._sse(tvals, ivals)

        # Greedy selection for 4 distinct ideals:
        best_matches = {}
        selected_ideals = set()
        # Flatten all pairs sorted by cost
        pairs = []
        for tcol, dic in costs.items():
            for icol, cost in dic.items():
                pairs.append((cost, tcol, icol))
        pairs.sort(key=lambda x: x[0])

        # iterate pairs and pick when both training and ideal are unassigned
        assigned_train = set()
        for cost, tcol, icol in pairs:
            if tcol in assigned_train:
                continue
            if icol in selected_ideals:
                continue
            best_matches[tcol] = icol
            assigned_train.add(tcol)
            selected_ideals.add(icol)
            if len(assigned_train) == len(train_cols):
                break

        # compute max absolute deviation per chosen pair
        max_deviations = {}
        for tcol, icol in best_matches.items():
            tvals = self.train_df[tcol].values
            ivals = np.interp(self.train_df["x"].values,
                              self.ideal_df["x"].values,
                              self.ideal_df[icol].values)
            max_deviations[icol] = float(np.max(np.abs(tvals - ivals)))

        return best_matches, max_deviations