from pathlib import Path
import math

# Base directory for CSV input files
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

class CSVFormatError(Exception):
    """
    Exception raised when an input CSV file has an invalid structure.

    This exception is used when:
    - Required columns are missing
    - Unexpected column names are encountered
    - The file structure does not match the expected format
    """
    pass

class DatabaseError(Exception):
    """
    Exception raised when a database-related operation fails.

    This exception is reserved for:
    - Connection issues
    - Table creation failures
    - Insert or commit errors
    """
    pass

SQRT2 = math.sqrt(2)
"""
Square root of 2, used as the scaling factor in the test-to-ideal
mapping threshold condition.
"""
