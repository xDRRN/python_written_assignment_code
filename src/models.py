from sqlalchemy.orm import declarative_base
from sqlalchemy import Column, Integer, Float

Base = declarative_base()
"""
SQLAlchemy ORM models base class.

All database tables are mapped using this shared declarative base.
"""

class Training(Base):
    """
    ORM model representing the training dataset.

    This table stores the independent variable `x` and the four
    dependent training functions `y1` to `y4`.
    """

    __tablename__ = "training"
    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column(Float)
    y1 = Column(Float)
    y2 = Column(Float)
    y3 = Column(Float)
    y4 = Column(Float)

class Ideal(Base):
    """
    ORM model representing the ideal functions dataset.

    This table dynamically contains 50 ideal functions `y1` to `y50`
    evaluated over the independent variable `x`.
    """

    __tablename__ = "ideal"
    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column(Float)

# Dynamically add y1..y50 columns to Ideal
for i in range(1, 51):
    setattr(Ideal, f"y{i}", Column(Float))

class Mapping(Base):
    """
    ORM model representing the mapping between test points and ideal functions.

    Each row stores:
    - the test x value
    - the test y value
    - the matched ideal function number
    - the absolute deviation (delta)
    """
    __tablename__ = "mapping"
    id = Column(Integer, primary_key=True, autoincrement=True)
    x = Column(Float)
    y_test = Column(Float)
    ideal_no = Column(Integer, nullable=True)
    delta = Column(Float)