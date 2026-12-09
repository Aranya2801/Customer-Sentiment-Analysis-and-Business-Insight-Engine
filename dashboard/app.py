"""Streamlit front end: paste one review or upload a CSV.

    streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csa.analyzer import Analyzer  # noqa: E402
from csa.report import to_markdown  # noqa: E402

st.set_page_config(page_title="Review insight", layout="wide")


@st.cache_resource
def get_analyzer():
    return Analyzer()


an = get_analyzer()
st.title("Customer review insight")
st.caption("TF-IDF sentiment model trained on women's clothing reviews. "
           "Out of that domain, read the scores with care (see reports/RESULTS.md).")

one, many = st.tabs(["Single review", "CSV upload"])

with one:
    text = st.text_area("Review", "Gorgeous color, but it runs a full size small and the zipper broke after one wear.")
    if st.button("Analyse") and text.strip():
        res = an.analyze(text)
        st.metric("Predicted sentiment", res["label"], f"{max(res['probs'].values()):.0%} confidence")
        st.bar_chart(pd.Series(res["probs"]))
        if res["aspects"]:
            st.dataframe(pd.DataFrame(res["aspects"]), hide_index=True, use_container_width=True)
        else:
            st.info("No aspect keywords found.")

with many:
    up = st.file_uploader("CSV with one review per row", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        cols = list(df.columns)
        c1, c2, c3 = st.columns(3)
        text_col = c1.selectbox("Text column", cols, index=cols.index("text") if "text" in cols else 0)
        group_col = c2.selectbox("Group by (optional)", ["(none)"] + cols)
        rating_col = c3.selectbox("Star rating (optional)", ["(none)"] + cols)
        with st.spinner("Scoring reviews"):
            res = an.analyze_frame(df, text_col, None if group_col == "(none)" else group_col,
                                   None if rating_col == "(none)" else rating_col)
        a = pd.DataFrame(res["aspects"])
        if len(a):
            st.subheader("Complaints by aspect")
            st.bar_chart(a.set_index("aspect")[["negative_share", "positive_share"]])
        md = to_markdown(res)
        st.markdown(md)
        st.download_button("Download report (markdown)", md, file_name="review_report.md")
