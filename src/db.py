from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from models import Base, Training, Ideal, Mapping
import pandas as pd

class DatabaseHandler:
    """
    Handles all database operations for the application.

    This class is responsible for:
    - Creating the SQLite database
    - Creating and resetting tables
    - Inserting training data, ideal functions, and mapping results
    """
    def __init__(self, db_path="functions.db"):
        """
        Initializes the database connection and session factory.
        
        :param db_path: Path to the SQLite database file (default is "functions.db").
        :type db_path: str, optional
        """
        self.db_path = db_path
        self.engine = create_engine(f"sqlite:///{self.db_path}", echo=False, future=True)
        self.Session = sessionmaker(bind=self.engine)

    def create_tables(self):
        """
        Drops all existing tables and recreates them.

        This ensures a clean database state before data insertion.
        """
        Base.metadata.drop_all(self.engine)
        Base.metadata.create_all(self.engine)

    def insert_training_data(self, df: pd.DataFrame):
        """
        Inserts training data into the database.
        
        :param df: DataFrame containing columns: x, y1, y2, y3, y4.
        :type df: pd.DataFrame
        """
        session = self.Session()
        try:
            for _, row in df.iterrows():
                obj = Training(
                    x=float(row["x"]),
                    y1=float(row["y1"]),
                    y2=float(row["y2"]),
                    y3=float(row["y3"]),
                    y4=float(row["y4"]),
                )
                session.add(obj)
            session.commit()
        finally:
            session.close()

    def insert_ideal_data(self, df: pd.DataFrame):
        """
        Inserts ideal function data into the database.
        
        :param df: DataFrame containing columns: x, y1, ..., y50.
        :type df: pd.DataFrame
        """
        session = self.Session()
        try:
            for _, row in df.iterrows():
                data = row.to_dict()
                obj = Ideal(**data)
                session.add(obj)
            session.commit()
        finally:
            session.close()

    def insert_mapping_results(self, df: pd.DataFrame):
        """
        Inserts test-to-ideal mapping results into the database.
        
        :param df: DataFrame containing columns: x, y_test, ideal_no, delta.
        :type df: pd.DataFrame
        """
        session = self.Session()
        try:
            for _, row in df.iterrows():
                obj = Mapping(
                    x=float(row["x"]),
                    y_test=float(row["y_test"]),
                    ideal_no=row["ideal_no"],
                    delta=row["delta"],
                )
                session.add(obj)
            session.commit()
        finally:
            session.close()