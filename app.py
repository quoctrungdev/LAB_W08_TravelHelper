"""
app.py - Streamlit web interface for MyTravelHelper.
Author: Luong Quoc Trung (25127536 - 25C04)
"""

import streamlit as st
from nlp_models import (
    DEFAULT_ASPECTS,
    DEFAULT_INTENTS,
    DEFAULT_TOPICS,
    NER_MODEL,
    SENTIMENT_MODEL,
    ZEROSHOT_MODEL,
    analyze_aspect_sentiment,
    analyze_sentiment,
    classify_intent_and_entities,
    detect_topics,
    load_pipelines,
)

st.set_page_config(page_title="MyTravelHelper", page_icon="✈️", layout="wide")


@st.cache_resource(show_spinner="Loading Hugging Face models locally (first run downloads weights)...")
def get_models():
    return load_pipelines()


st.title("✈️ MyTravelHelper — Travel Text Assistant")
st.caption("Sinh viên thực hiện: **Lương Quốc Trung** | MSSV: **25127536** | Lớp: **25C04**")

with st.sidebar:
    st.header("Model Information")
    st.markdown(
        f"""
        - **Sentiment:** `{SENTIMENT_MODEL}`
        - **Zero-Shot:** `{ZEROSHOT_MODEL}`
        - **NER:** `{NER_MODEL}`
        """
    )
    st.info("All models run locally on CPU using free Hugging Face `transformers` pipelines.")

sentiment_pipe, zeroshot_pipe, ner_pipe = get_models()

tab1, tab2, tab3 = st.tabs(
    [
        "1. Review Sentiment & Aspects",
        "2. Request Intent & Entities",
        "3. Review Topic Detection",
    ]
)

with tab1:
    st.subheader("Analyze Travel Review Sentiment (Overall & Aspect-Based)")
    sample_review = (
        "The hotel rooms were spotless and the staff service was super friendly, "
        "but the breakfast food was average and the price was quite expensive."
    )
    review_input = st.text_area("Enter a travel review:", value=sample_review, height=110, key="rev_sent")
    aspects_text = st.text_input("Aspects to evaluate (comma-separated):", value=", ".join(DEFAULT_ASPECTS))

    if st.button("Analyze Sentiment", type="primary"):
        aspects = [a.strip() for a in aspects_text.split(",") if a.strip()]
        overall = analyze_sentiment(review_input, sentiment_pipe)

        col1, col2 = st.columns(2)
        col1.metric("Overall Sentiment", overall["label"].upper())
        col2.metric("Confidence Score", f"{overall['score']:.2%}")

        st.markdown("#### Aspect-Based Sentiment")
        aspect_results = analyze_aspect_sentiment(review_input, aspects, sentiment_pipe, zeroshot_pipe)
        if aspect_results:
            st.dataframe(aspect_results, use_container_width=True)
        else:
            st.warning("No specific aspects detected with sufficient confidence.")

with tab2:
    st.subheader("Classify User Intent & Extract Entities")
    sample_request = "I want to find a hotel in Da Nang next weekend for 3 days."
    request_input = st.text_input("Enter a user request:", value=sample_request, key="req_int")
    intents_text = st.text_input("Candidate intents (comma-separated):", value=", ".join(DEFAULT_INTENTS))

    if st.button("Analyze Request", type="primary"):
        intents = [i.strip() for i in intents_text.split(",") if i.strip()]
        res = classify_intent_and_entities(request_input, intents, zeroshot_pipe, ner_pipe)

        col1, col2 = st.columns(2)
        col1.metric("Predicted Intent", res["intent"] or "N/A")
        col2.metric("Confidence", f"{res['intent_score']:.2%}")

        st.markdown("#### Extracted Entities")
        if res["entities"]:
            st.dataframe(res["entities"], use_container_width=True)
        else:
            st.info("No named or time entities found.")

        with st.expander("All Intent Scores"):
            st.dataframe(res["all_intents"], use_container_width=True)

with tab3:
    st.subheader("Detect Topics Mentioned in a Travel Review")
    sample_topic_rev = (
        "Our flight was delayed, but the airport shuttle was convenient. "
        "The resort room had a great ocean view and the seafood was delicious."
    )
    topic_input = st.text_area("Enter a travel review:", value=sample_topic_rev, height=110, key="rev_top")
    topics_text = st.text_input("Candidate topics (comma-separated):", value=", ".join(DEFAULT_TOPICS))
    threshold = st.slider("Confidence threshold", min_value=0.1, max_value=0.9, value=0.45, step=0.05)

    if st.button("Detect Topics", type="primary"):
        topics = [t.strip() for t in topics_text.split(",") if t.strip()]
        topic_results = detect_topics(topic_input, topics, zeroshot_pipe, threshold=threshold)
        detected = [t["topic"] for t in topic_results if t["mentioned"]]

        st.success(f"Detected Topics: {', '.join(detected) if detected else 'None'}")
        st.dataframe(topic_results, use_container_width=True)
