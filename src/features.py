import numpy as np
import pandas as pd

BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYS = [f"PAY_AMT{i}" for i in range(1, 7)]
DELAYS = [f"PAY_{i}" for i in range(1, 7)]

def add_features(df):
    df = df.copy()
    df["avg_bill"] = df[BILLS].mean(axis=1)
    df["avg_payment"] = df[PAYS].mean(axis=1)
    df["utilization"] = df["BILL_AMT1"] / df["LIMIT_BAL"]
    df["pay_ratio"] = (df[PAYS].sum(axis=1) / (df[BILLS].sum(axis=1).abs() + 1)).clip(0, 5)
    df["max_delay"] = df[DELAYS].max(axis=1)
    df["n_late"] = (df[DELAYS] > 0).sum(axis=1)
    df["delay_trend"] = df["PAY_1"] - df["PAY_6"]
    df["bill_velocity"] = df["BILL_AMT1"] - df["BILL_AMT6"]
    return df