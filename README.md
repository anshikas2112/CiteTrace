# CiteTrace — Verifiable PDF Q&A with Visual Source Highlighting

**CiteTrace** is a local-first Retrieval-Augmented Generation (RAG) application that answers questions over PDF documents and verifies every claim with **page-level yellow visual highlights** and a **cosine-similarity citation grounding score**.

## Key Features
* **Hybrid Retrieval (FAISS + BM25 via RRF):** Combines dense semantic search (`all-MiniLM-L6-v2` + `FAISS`) with lexical keyword matching (`rank_bm25`) using Reciprocal Rank Fusion and a tunable semantic-vs-keyword slider.
* **Structured Citation Grounding:** Uses Pydantic schema enforcement (`with_structured_output`) on Groq (`qwen/qwen3.8-27b`) to extract verbatim supporting quotes alongside synthesized answers.
* **Visual PDF Page & Chunk Highlighting:** Renders cited PDF pages as annotated images via **PyMuPDF (`fitz`)** with yellow highlight boxes drawn directly over matching text, paired with fuzzy sentence highlighting.
* **Grounding Confidence Metric:** Computes embedding cosine similarity between retrieved passages and extracted verbatim quotes to quantify citation reliability.

## Tech Stack
* **Orchestration & LLM:** LangChain, Groq API (`qwen/qwen3.8-27b`), Pydantic
* **Embeddings & Retrieval:** Hugging Face (`all-MiniLM-L6-v2`), FAISS, BM25 (`rank-bm25`)
* **PDF Parsing & Visual Rendering:** PyPDF, PyMuPDF (`fitz`)
* **UI:** Streamlit

## Local Setup

1. Clone the repository and create a virtual environment:
   git clone https://github.com/your-username/CiteTrace.git
   cd CiteTrace
   python3 -m venv venv
   source venv/bin/activate

2. Install dependencies:
   pip install -r requirements.txt

3. Create a `.env` file in the root directory and add your Groq API key:
   GROQ_API_KEY=your_groq_api_key

4. Run the application:
   streamlit run app.py