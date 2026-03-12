# Ideal Function Mapping Project

This project selects the best matching ideal functions for a given training dataset, 
maps test points to these ideal functions using a statistical threshold, stores all
results in a SQLite database, and visualizes the outcome using Bokeh.

---

## Prerequesites
To follow good coding practices, it is recommended to run this project inside a Python virtual environment.

### 1. Create and activate the virtual environment
```bash
python -m venv WAssignment
.\WAssignment\Scripts\Activate.ps1   # On Windows PowerShell
```

### 2. Install the required dependencies
Next it is essential to install the relevant dependencies using the requirements.txt file included in the source files.
```bash
pip install -r requirements.txt
```
The technologies used are the following:
- Python 3
- Pandas
- NumPy
- SQLAlchemy
- Bokeh
- SQLite
- unittest

## Project Structure
WAssignment/
│
├── data/
│   ├── train.csv
│   ├── ideal.csv
│   └── test.csv
│
├── src/
│   ├── __init__.py
│   ├── utils.py         # Constants and custom exceptions
│   ├── models.py        # SQLAlchemy ORM database models
│   ├── db.py            # Database handler and insert operations
│   ├── loader.py        # CSV loaders for training, ideal, and test data
│   ├── selector.py     # Ideal function selection logic
│   ├── mapper.py       # Test point mapping logic
│   ├── visualiser.py   # Bokeh visualisation
│   └── main.py         # Main execution pipeline
│
├── tests/
│   └── test_pipeline.py   # End-to-end unit test suite
│
├── functions.db       # SQLite database (auto-generated)
├── plot.html          # Visualisation output (auto-generated)
└── README.md

## Description of Source Files
`utils.py`: Defines constants and custom exceptions used across the project
`models.py`: Defines SQLAlchemy ORM models for training, ideal, and mapping tables
`db.py`: Handles database creation and data insertion
`loader.py`: Loads and validates CSV files
`selector.py`: Selects the best ideal functions using least squares
`mapper.py`: Maps test points to ideal functions using deviation thresholds
`visualiser.py`: Creates interactive Bokeh plots
`main.py`: Runs the full data processing pipeline
`test_pipeline.py`: Tests the full system end-to-end

## How to run the project
Make sure you are inside the project root directory (WAssignment/) and that the
virtual environment is activated.

```bash
python src/main.py
```
## How to run Unit Tests
From the project root directory:

```bash
python -m unittest tests/test_pipeline.py -v
```
This will validate:
- Training data loading
- Ideal data loading
- Complete mapping pipeline

## Outputs

- `functions.db` → SQLite database containing training, ideal, and mapping results  
- `plot.html` → Interactive Bokeh visualisation of the final mapping