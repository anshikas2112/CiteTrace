import os
import re
import math
import tempfile
from difflib import SequenceMatcher

import fitz  # PyMuPDF
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq

load_dotenv(override=True)

st.set_page_config(page_title="CiteTrace — Highlighted PDF RAG", layout="wide")
st.title("CiteTrace: Verifiable PDF Q&A with Visual Source Highlighting")


class CitedAnswer(BaseModel):
    answer: str = Field(
        description="Clear, concise answer grounded strictly in the provided context."
    )
    exact_quotes: list[str] = Field(
        description="1 to 3 exact verbatim sentences or phrases copied word-for-word from the context that support the answer."
    )


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def clean_pdf_text(text: str) -> str:
    # Fix line-break hyphenation ("sig- nature" -> "signature") and normalize spaces
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_indexes(uploaded_file):
    pdf_bytes = uploaded_file.getvalue()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    pages = loader.load()
    os.remove(tmp_path)

    non_empty_pages = [p for p in pages if p.page_content and p.page_content.strip()]
    if not non_empty_pages:
        return None, None, None

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(non_empty_pages)
    if not chunks:
        return None, None, None

    embeddings = load_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    bm25_retriever = BM25Retriever.from_documents(chunks)
    return vectorstore, bm25_retriever, pdf_bytes


# Feature 3: Hybrid Search (FAISS Dense + BM25 Lexical via Reciprocal Rank Fusion)
def hybrid_retrieve(query: str, vectorstore, bm25_retriever, k: int = 3, alpha: float = 0.6):
    fetch_k = max(k * 2, 6)
    bm25_retriever.k = fetch_k

    dense_docs = vectorstore.similarity_search(query, k=fetch_k)
    sparse_docs = bm25_retriever.invoke(query)

    rrf_scores = {}
    doc_map = {}

    for rank, doc in enumerate(dense_docs):
        key = (doc.metadata.get("page", 0), doc.page_content[:120])
        doc_map[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + alpha * (1.0 / (60 + rank + 1))

    for rank, doc in enumerate(sparse_docs):
        key = (doc.metadata.get("page", 0), doc.page_content[:120])
        doc_map[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 - alpha) * (1.0 / (60 + rank + 1))

    ranked_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    return [doc_map[key] for key in ranked_keys[:k]]


# Feature 1A: Fuzzy + Hyphen-Cleaned Text Highlighting
def highlight_text(passage: str, quotes: list[str]) -> str:
    cleaned_passage = clean_pdf_text(passage)
    sentences = re.split(r"(?<=[.!?])\s+", cleaned_passage)
    highlighted_sentences = []

    for sent in sentences:
        matched = False
        for q in quotes:
            clean_q = clean_pdf_text(q)
            if len(clean_q) < 10:
                continue
            if clean_q.lower() in sent.lower() or sent.lower() in clean_q.lower():
                matched = True
                break
            if SequenceMatcher(None, sent.lower(), clean_q.lower()).ratio() >= 0.72:
                matched = True
                break

        if matched:
            highlighted_sentences.append(
                f'<mark style="background-color:#ffe066; color:#000; padding:2px 4px; border-radius:4px;">{sent}</mark>'
            )
        else:
            highlighted_sentences.append(sent)

    return " ".join(highlighted_sentences)


# Feature 1B: Grounding Confidence Score (Cosine Similarity)
def compute_grounding_score(quotes: list[str], docs: list) -> float:
    if not quotes or not docs:
        return 0.0
    embeddings = load_embeddings()
    quote_vecs = embeddings.embed_documents([clean_pdf_text(q) for q in quotes])
    doc_vecs = embeddings.embed_documents([clean_pdf_text(d.page_content) for d in docs])

    def cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
        return dot / norm if norm else 0.0

    best_scores = [max(cosine(qv, dv) for dv in doc_vecs) for qv in quote_vecs]
    return round((sum(best_scores) / len(best_scores)) * 100, 1)


# Feature 2: Render Real Highlighted PDF Page Image via PyMuPDF (fitz)
def render_highlighted_pdf_page(pdf_bytes: bytes, page_index: int, quotes: list[str]) -> bytes:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc[page_index]

    for q in quotes:
        clean_q = clean_pdf_text(q)
        # Search using sliding 5-word windows so line breaks on the PDF never miss
        words = clean_q.split()
        search_phrases = [clean_q] if len(words) <= 6 else [
            " ".join(words[i : i + 5]) for i in range(0, len(words), 4)
        ]
        for phrase in search_phrases:
            if len(phrase) < 12:
                continue
            rects = page.search_for(phrase)
            for rect in rects:
                annot = page.add_highlight_annot(rect)
                annot.set_colors(stroke=(1, 0.92, 0.23))
                annot.update()

    pix = page.get_pixmap(dpi=150)
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes


# Sidebar: Upload & Hybrid Retrieval Controls
with st.sidebar:
    st.header("1. Upload Document")
    pdf_file = st.file_uploader("Upload any PDF", type=["pdf"])
    if pdf_file and (
        "current_file" not in st.session_state
        or st.session_state.current_file != pdf_file.name
    ):
        with st.spinner("Building Hybrid FAISS + BM25 indexes locally..."):
            vs, bm25, pdf_bytes = build_indexes(pdf_file)
            if vs is None:
                st.error("No extractable text found in this PDF. Please upload a text-based PDF.")
                st.stop()
            st.session_state.vectorstore = vs
            st.session_state.bm25 = bm25
            st.session_state.pdf_bytes = pdf_bytes
            st.session_state.current_file = pdf_file.name
            st.session_state.last_result = None

    if st.session_state.get("current_file"):
        st.success(f"Indexed: {st.session_state.current_file}")

    st.divider()
    st.header("Retrieval Settings")
    alpha = st.slider(
        "Semantic (FAISS) vs. Keyword (BM25) Weight",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.1,
        help="1.0 = Pure Vector Search | 0.0 = Pure BM25 Keyword Search | 0.6 = Hybrid RRF",
    )
    top_k = st.slider("Passages to Retrieve (k)", min_value=2, max_value=5, value=3)

if "vectorstore" not in st.session_state:
    st.info("Upload a PDF in the left sidebar to begin.")
    st.stop()

col_chat, col_sources = st.columns([1.05, 1.1])

with col_chat:
    st.header("2. Ask a Question")
    with st.form("qa_form"):
        query = st.text_input(
            "Ask something specific about your PDF:",
            placeholder="e.g., What detection models or evaluation metrics are used?",
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted and query:
        try:
            with st.spinner("Running Hybrid Search & verifying citations..."):
                docs = hybrid_retrieve(
                    query,
                    st.session_state.vectorstore,
                    st.session_state.bm25,
                    k=top_k,
                    alpha=alpha,
                )

                context = "\n\n".join(
                    [f"[Page {d.metadata.get('page', 0) + 1}]: {clean_pdf_text(d.page_content)}" for d in docs]
                )

                llm = ChatGroq(
                    model="qwen/qwen3.8-27b",
                    temperature=0,
                    api_key=os.getenv("GROQ_API_KEY"),
                )
                structured_llm = llm.with_structured_output(CitedAnswer)

                prompt = (
                    "Answer the user's question using ONLY the context below. "
                    "Copy 1 to 3 exact verbatim sentences from the context into exact_quotes.\n\n"
                    f"Context:\n{context}\n\nQuestion: {query}"
                )
                result = structured_llm.invoke(prompt)
                confidence = compute_grounding_score(result.exact_quotes, docs)
                st.session_state.last_result = (result, docs, confidence)
        except Exception as e:
            st.error(f"Error: {e}")

    if st.session_state.get("last_result"):
        result, _, confidence = st.session_state.last_result
        st.subheader("Answer")
        st.metric(label="Citation Grounding Score", value=f"{confidence}%")
        st.write(result.answer)

        if result.exact_quotes:
            with st.expander("View Extracted Verbatim Quotes", expanded=True):
                for q in result.exact_quotes:
                    st.markdown(f"> *\"{clean_pdf_text(q)}\"*")

with col_sources:
    st.header("3. Visual Source Proof")
    if st.session_state.get("last_result"):
        result, docs, _ = st.session_state.last_result
        tab_pdf, tab_chunks = st.tabs(["Highlighted PDF Page", "Highlighted Text Chunks"])

        with tab_pdf:
            cited_pages = sorted(list({d.metadata.get("page", 0) for d in docs}))
            selected_page = st.selectbox(
                "Select Cited Page:",
                options=cited_pages,
                format_func=lambda p: f"Page {p + 1}",
            )
            page_img = render_highlighted_pdf_page(
                st.session_state.pdf_bytes, selected_page, result.exact_quotes
            )
            st.image(page_img, caption=f"Page {selected_page + 1} with Yellow Highlight Annotations", use_container_width=True)

        with tab_chunks:
            for i, doc in enumerate(docs, 1):
                page_num = doc.metadata.get("page", 0) + 1
                st.markdown(f"**Chunk {i} — Page {page_num}**")
                rendered = highlight_text(doc.page_content, result.exact_quotes)
                st.markdown(
                    f'<div style="border:1px solid #444; padding:12px; border-radius:8px; margin-bottom:12px; line-height:1.6;">{rendered}</div>',
                    unsafe_allow_html=True,
                )
    else:
        st.caption("Upload a PDF and ask a question to inspect highlighted PDF pages and text chunks.")
