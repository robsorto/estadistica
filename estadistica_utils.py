"""Utilidades compartidas por los notebooks del curso.

Concentra la carga de datasets y el escalamiento de variables, que antes se
repetían al inicio de casi todos los notebooks.
"""

import os

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

CARS_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cars.csv")

IRIS_FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def load_cars(path=CARS_CSV):
    """Carga el dataset de automóviles usado en las clases 04 a 17."""
    return pd.read_csv(path)


def load_iris():
    """Carga el dataset iris que trae seaborn."""
    return sns.load_dataset("iris")


def scale_features(df, columns=IRIS_FEATURES):
    """Estandariza `columns` (media 0, desviación estándar 1)."""
    return StandardScaler().fit_transform(df[columns].values)


def covariance_matrix(df, columns=IRIS_FEATURES):
    """Matriz de covarianza de `columns` luego de estandarizarlas."""
    return np.cov(scale_features(df, columns).T)
