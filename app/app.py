import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
import streamlit as st, pandas as pd, joblib, shap
import matplotlib.pyplot as plt
from src.features import add_features

st.set_page_config(page_title="Loan Risk Assessment", layout="wide")
art = joblib.load(os.path.join(ROOT, "models", "loan_model.joblib"))
model, cols, LO, HI = art["model"], art["columns"], art["lo"], art["hi"]

@st.cache_data
def load_test():
    path = os.path.join(ROOT, "data", "processed", "test.csv")
    return pd.read_csv(path).drop(columns=["AGE_GROUP"], errors="ignore")

test = load_test()
RAW = [c for c in test.columns if c not in ("default", "SEX", "AGE")]

st.title("Loan Default Risk Assessment")
st.caption("Explainable credit-risk model. Age and gender are never used as inputs. "
           "Educational project, not a real lending tool.")

idx = st.number_input("Applicant # (held-out test set)", 0, len(test) - 1, 0)
with st.expander("View / edit applicant data"):
    edited = st.data_editor(test.loc[[idx], RAW].reset_index(drop=True),
                            use_container_width=True)

if st.button("Assess applicant", type="primary"):
    X = add_features(edited)[cols]
    p = float(model.predict_proba(X)[0, 1])
    left, right = st.columns([1, 2])
    with left:
        st.metric("Risk score", f"{p:.2f}")
        if p < LO:
            st.success("Decision: APPROVE")
        elif p >= HI:
            st.error("Decision: REJECT")
        else:
            st.warning("Decision: MANUAL REVIEW")
        st.caption(f"Approve below {LO}, reject at or above {HI}. "
                   f"Actual outcome: {'defaulted' if test.loc[idx, 'default'] == 1 else 'repaid'}.")
    with right:
        st.subheader("Why this score?")
        sv = shap.TreeExplainer(model)(X)
        shap.plots.waterfall(sv[0], max_display=8, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)