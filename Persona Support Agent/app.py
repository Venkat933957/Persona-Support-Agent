import streamlit as st

from src.classifier import classify_persona
from src.rag_pipeline import LocalRAGPipeline
from src.generator import generate_response
from src.escalator import (
    should_escalate,
    generate_handoff_summary
)

st.set_page_config(
    page_title="Persona Adaptive Support Agent",
    layout="wide"
)

st.title(
    "🤖 Persona-Adaptive Customer Support Agent"
)

if "history" not in st.session_state:
    st.session_state.history = []

if "rag" not in st.session_state:

    rag = LocalRAGPipeline()

    try:
        count = rag.collection.count()

        if count == 0:
            rag.ingest_documents("data")

    except:
        rag.ingest_documents("data")

    st.session_state.rag = rag

query = st.text_area(
    "Customer Message"
)

if st.button("Submit"):

    rag = st.session_state.rag

    persona_data = classify_persona(query)

    persona = persona_data["persona"]

    docs = rag.retrieve_context(
        query,
        top_k=3
    )

    escalation = should_escalate(
        query=query,
        retrieved_docs=docs,
        dissatisfaction_count=0
    )

    st.subheader("Detected Persona")
    st.success(persona)

    st.subheader("Retrieved Sources")

    for doc in docs:

        st.write(
            f"{doc['source']} | Score={round(doc['score'],2)}"
        )

    if escalation:

        st.error(
            "Escalated To Human Support"
        )

        handoff = generate_handoff_summary(
            persona=persona,
            issue=query,
            history=st.session_state.history,
            docs=docs
        )

        st.subheader(
            "Handoff Summary"
        )

        st.code(
            handoff,
            language="json"
        )

    else:

        answer = generate_response(
            query=query,
            persona=persona,
            context_chunks=docs
        )

        st.subheader(
            "Generated Response"
        )

        st.write(answer)

        st.session_state.history.append(
            {
                "user": query,
                "assistant": answer
            }
        )