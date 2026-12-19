import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd, joblib
from src.features import add_features

TRAIN, TEST = "data/processed/train.csv", "data/processed/test.csv"

def load(p):
    return pd.read_csv(p).drop(columns=["AGE_GROUP"], errors="ignore")

def test_split_sizes():
    assert len(load(TRAIN)) + len(load(TEST)) == 30000

def test_split_is_stratified():
    assert abs(load(TRAIN)["default"].mean() - load(TEST)["default"].mean()) < 0.01

def test_features_are_finite():
    f = add_features(load(TRAIN)).select_dtypes("number")
    assert np.isfinite(f.values).all()

def test_features_are_row_independent():
    # leakage check: one row's features must not depend on any other row
    df = load(TEST).head(200)
    batch = add_features(df).head(20).reset_index(drop=True)
    single = pd.concat([add_features(df.iloc[[i]]) for i in range(20)]).reset_index(drop=True)
    pd.testing.assert_frame_equal(batch, single)

def test_sensitive_features_excluded():
    cols = joblib.load("models/loan_model.joblib")["columns"]
    assert "SEX" not in cols and "AGE" not in cols

def test_thresholds_valid():
    art = joblib.load("models/loan_model.joblib")
    assert 0 < art["lo"] < art["hi"] < 1