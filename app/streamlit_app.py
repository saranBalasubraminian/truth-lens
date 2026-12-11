"""Truth Lens demo: paste a headline or article, see the score and the phrases behind it.

    streamlit run app/streamlit_app.py
"""

import streamlit as st

from truthlens import explain, model

st.set_page_config(page_title="Truth Lens", page_icon="🔎")
st.title("🔎 Truth Lens")
st.caption("Scores writing style (clickbait, sensational wording, vague sourcing). "
           "It does not check facts.")


@st.cache_resource
def load_model():
    return model.load("models/baseline.joblib")


text = st.text_area("Headline or article", height=160,
                    placeholder="BREAKING: You won't believe what they're hiding...")

if text.strip():
    result = explain.explain(load_model(), text, top_k=15)
    score = result["score"]
    st.metric("Misleading-style score", f"{score:.0%}")
    st.progress(score)

    st.markdown("**Why:** <span style='color:#dc2626'>red</span> pushed toward misleading, "
                "<span style='color:#16a34a'>green</span> toward reliable.", unsafe_allow_html=True)
    st.markdown(f"<div style='line-height:1.8'>{explain.to_html(text, result['phrases'])}</div>",
                unsafe_allow_html=True)

    with st.expander("Phrase weights"):
        st.table([{"phrase": p["text"], "weight": p["weight"]} for p in result["phrases"]])
