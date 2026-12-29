
import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Convert numerical columns
        for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
            X[col] = pd.to_numeric(X[col], errors="coerce")

        # Tenure grouping
        X["TenureGroup"] = pd.cut(
            X["tenure"],
            bins=[-1, 12, 24, 48, 72, np.inf],
            labels=["0-12", "13-24", "25-48", "49-72", "73+"]
        ).astype("object")

        # Service count
        service_columns = [
            "PhoneService",
            "MultipleLines",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies"
        ]

        X["ServiceCount"] = (
            X[service_columns].eq("Yes").sum(axis=1)
        )

        # Monthly-to-total charges ratio
        X["MonthlyTotalRatio"] = (
            X["MonthlyCharges"] / (X["TotalCharges"] + 1)
        )

        return X
