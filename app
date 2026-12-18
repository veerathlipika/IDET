import os
import re
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

KT_FILE = "idet_kt.txt"
GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

st.set_page_config(page_title="IDET Knowledge Assistant", page_icon="📄", layout="wide")

st.markdown("""
<style>
.main-title {font-size: 42px; font-weight: 700; margin-bottom: 4px;}
.subtitle {color:#777; font-size:18px; margin-bottom:25px;}
.answer-box {padding:20px; border-radius:12px; border:1px solid #777; margin-top:12px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">📄 IDET Knowledge Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">RAG assistant restricted to the IDET — Important Document Expiry Tracker KT</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("IDET RAG System")
    st.write("This assistant answers questions using only the IDET Knowledge Transfer document.")
    st.divider()
    st.subheader("RAG Pipeline")
    st.write("1. Load IDET KT")
    st.write("2. Split IDET KT into chunks")
    st.write("3. Create embeddings")
    st.write("4. Retrieve relevant IDET chunks")
    st.write("5. Generate answer from IDET context")
    st.divider()
    st.info("Knowledge scope: IDET project only.")

if not os.path.exists(KT_FILE):
    st.error("IDET knowledge base not found. Make sure 'idet_kt.txt' is in the repository.")
    st.stop()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    st.error("GEMINI_API_KEY is not configured. Add it in Render → Environment Variables.")
    st.stop()

client = genai.Client(api_key=API_KEY)

@st.cache_data
def load_idet_knowledge():
    with open(KT_FILE, "r", encoding="utf-8") as file:
        return file.read()

def split_text(text, chunk_size=1200, overlap=200):
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks, start = [], 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]

        if end < len(text):
            last_break = max(
                chunk.rfind("\n\n"),
                chunk.rfind(". "),
                chunk.rfind(" ")
            )

            if last_break > chunk_size * 0.60:
                end = start + last_break + 1
                chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk.strip())

        next_start = end - overlap
        start = end if next_start <= start else next_start

    return chunks

@st.cache_resource
def build_idet_index():
    chunks = split_text(load_idet_knowledge())

    if not chunks:
        return [], np.empty((0, 0), dtype=np.float32)

    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=chunks,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768
        ),
    )

    matrix = np.array(
        [item.values for item in result.embeddings],
        dtype=np.float32
    )

    return chunks, matrix

def create_query_embedding(question):
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768
        ),
    )

    return np.array(
        result.embeddings[0].values,
        dtype=np.float32
    )

def cosine_similarity(query_vector, matrix):
    return np.dot(matrix, query_vector) / (
        np.linalg.norm(matrix, axis=1)
        * np.linalg.norm(query_vector)
        + 1e-10
    )

def retrieve_idet_context(question, chunks, embeddings, top_k=4):
    query_vector = create_query_embedding(question)

    scores = cosine_similarity(
        query_vector,
        embeddings
    )

    indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "text": chunks[i],
            "score": float(scores[i])
        }
        for i in indices
    ]

def generate_idet_answer(question, retrieved_chunks):

    context = "\n\n".join(
        f"IDET KT SOURCE {i+1}:\n{x['text']}"
        for i, x in enumerate(retrieved_chunks)
    )

    prompt = f"""
You are the IDET Knowledge Assistant.

IDET means Important Document Expiry Tracker.

STRICT SCOPE:
Answer ONLY questions about the IDET project.

RULES:
1. Use ONLY the IDET KT context below.
2. Do not use web search or outside knowledge.
3. Do not invent IDET features, technologies, APIs, database details, workflows, or implementation details.
4. If the question is unrelated to IDET, say exactly:
I can answer only questions related to the IDET (Important Document Expiry Tracker) project.
5. If the question is about IDET but the answer is not in the supplied context, say exactly:
That information is not available in the IDET knowledge base.
6. Keep the answer clear and concise.

IDET KT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    interaction = client.interactions.create(
        model=GENERATION_MODEL,
        input=prompt
    )

    return interaction.output_text.strip()

chunks_preview = split_text(load_idet_knowledge())

st.success(
    f"IDET knowledge base loaded: {len(chunks_preview)} chunks"
)

st.subheader("Ask about IDET")

examples = [
    "What is IDET?",
    "What problem does IDET solve?",
    "What database does IDET use?",
    "How does IDET track document expiry?",
    "What APIs are integrated with IDET?",
    "How does Google Calendar integration work?",
    "What is the AI Renewal Assistant?",
    "What technologies are used in the IDET frontend?",
]

cols = st.columns(2)

for i, example in enumerate(examples):

    if cols[i % 2].button(
        example,
        key=f"example_{i}",
        use_container_width=True
    ):
        st.session_state["question"] = example

question = st.text_input(
    "Your IDET question",
    value=st.session_state.get("question", ""),
    placeholder="Example: What database does IDET use?"
)

ask = st.button(
    "🔍 Ask IDET",
    type="primary",
    use_container_width=True
)

if ask and question.strip():

    try:

        with st.spinner("Preparing the IDET knowledge base..."):
            chunks, embeddings = build_idet_index()

        with st.spinner("Retrieving relevant IDET information..."):
            retrieved = retrieve_idet_context(
                question,
                chunks,
                embeddings,
                top_k=4
            )

        best_score = retrieved[0]["score"] if retrieved else 0.0

        if best_score < 0.25:

            st.warning(
                "I can answer only questions related to the IDET "
                "(Important Document Expiry Tracker) project, "
                "and this question did not sufficiently match "
                "the IDET knowledge base."
            )

            st.stop()

        with st.spinner("Generating an IDET-only answer..."):
            answer = generate_idet_answer(
                question,
                retrieved
            )

        st.subheader("Answer")

        st.markdown(
            f'<div class="answer-box">{answer}</div>',
            unsafe_allow_html=True
        )

        st.subheader("Retrieved IDET Sources")

        for i, item in enumerate(retrieved):

            with st.expander(
                f"IDET Source {i+1} — similarity: {item['score']:.3f}"
            ):
                st.write(item["text"])

    except Exception as error:

        st.error(
            "The IDET RAG system encountered an error."
        )

        st.code(str(error))

        st.info(
            "Check the Render logs and confirm GEMINI_API_KEY "
            "is configured correctly."
        )
