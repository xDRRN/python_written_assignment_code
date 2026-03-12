from pathlib import Path
import pandas as pd
from utils import DATA_DIR, CSVFormatError

class BaseLoader:
    """
    Abstract base class for the CSV data loaders.

    This class is the common base for loading the 3 CSV files
    into pandas DataFrames.
    """
    def __init__(self, path: Path):
        """
        Initializes the loader with a file path.
        
        :param path: Path to the CSV file to be loaded.
        :type path: Path
        """
        self.path = Path(path)

    def load(self) -> pd.DataFrame:
        """
        Loads the CSV file into a pandas DataFrame.
        
        :return: Loaded and validated data.
        :rtype: pd.DataFrame
        :raises NotImplementedError: If called directly on the base class.
        """
        raise NotImplementedError

class TrainingLoader(BaseLoader):
    """
    Loader for the train.csv dataset file.

    Expects the columns: x, y1, y2, y3, y4.
    """
    def load(self) -> pd.DataFrame:
        """
        Loads and validates the training dataset.
        
        :return: DataFrame containing sorted training data with columns: x, y1, y2, y3, y4.
        :rtype: pd.DataFrame
        :raises CSVFormatError: If required columns are missing.
        """
        df = pd.read_csv(self.path)
        expected = ["x", "y1", "y2", "y3", "y4"]
        missing = [c for c in expected if c not in df.columns]
        if missing:
            raise CSVFormatError(f"Training CSV missing columns: {missing}")
        # ensure sorted by x
        df = df.sort_values("x").reset_index(drop=True)
        return df[expected]

class IdealLoader(BaseLoader):
    """
    Loader for the ideal.csv functions data file.

    Expects column 'x' and multiple ideal function columns
    (typically y1 to y50).
    """
    def load(self) -> pd.DataFrame:
        """
        Loads and validates the ideal functions dataset.
        
        :return: DataFrame containing sorted ideal function data.
        :rtype: pd.DataFrame
        :raises CSVFormatError:  If column 'x' is missing.
        """
        df = pd.read_csv(self.path)
        # expect first column 'x' and columns y1..y50 (but generic check)
        if "x" not in df.columns:
            raise CSVFormatError("Ideal CSV must include 'x' column.")
        # keep sorted by x
        df = df.sort_values("x").reset_index(drop=True)
        return df

class TestLoader(BaseLoader):
    """
    Loader for the test dataset CSV file.

    Expects the columns: x, y.
    """
    def load(self) -> pd.DataFrame:
        """
        Loads and validates the test.csv dataset.
        
        :return: DataFrame containing sorted test data with columns: x, y.
        :rtype: pd.DataFrame
        :raises CSVFormatError: If required columns are missing.
        """
        df = pd.read_csv(self.path)
        expected = ["x", "y"]
        missing = [c for c in expected if c not in df.columns]
        if missing:
            raise CSVFormatError(f"Test CSV missing columns: {missing}")
        df = df.sort_values("x").reset_index(drop=True)
        return df[expected]