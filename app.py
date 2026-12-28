
import streamlit as st
import textwrap

from src.text_splitter import chunk_pages
from src.document_loader import load_pdf
from src.embeddings import generate_embeddings
from src.vector_store import create_vector_store
from src.keyword_search import create_bm25_index, keyword_search
from src.retriever import search_documents
from src.hybrid_search import hybrid_search

from src.generator import (
    generate_claim_level_answer,
    verify_claim_level_answer,
    NO_ANSWER
)


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Evidentia | AI Document Intelligence",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.block-container {
    max-width: 1150px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}

h1, h2, h3 {
    letter-spacing: -0.5px;
}

p {
    line-height: 1.7;
}

/* Header */

.hero {
    padding: 1.5rem 0 2rem 0;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 2rem;
    font-weight: 750;
    letter-spacing: -1px;
}

.brand-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 48px;
    height: 48px;
    border-radius: 14px;
    background: linear-gradient(135deg, #6558e8, #9185ff);
    color: white;
    font-size: 25px;
}

.brand-tag {
    color: #9287ff;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.hero-description {
    color: #9ca3af;
    font-size: 1rem;
    margin-top: 8px;
}

/* Section labels */

.section-caption {
    color: #9287ff;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

/* Cards */

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
}

/* Buttons */

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
    transition: all 0.2s ease;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6558e8, #8174f5);
    border: none;
    color: white;
}

/* Inputs */

.stTextInput input {
    border-radius: 9px;
    min-height: 45px;
}

/* File uploader */

[data-testid="stFileUploader"] {
    border-radius: 12px;
}

/* Status */

.status-text {
    color: #34d399;
    font-size: 0.9rem;
    font-weight: 600;
}

/* Answer */

.answer-label {
    color: #9287ff;
    font-weight: 700;
    font-size: 0.78rem;
    letter-spacing: 1.3px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

/* Sources */

.source-heading {
    font-weight: 700;
    font-size: 0.95rem;
}

.source-evidence {
    color: #9ca3af;
    font-size: 0.9rem;
    line-height: 1.7;
}

/* Divider */

hr {
    margin-top: 1.5rem;
    margin-bottom: 1.5rem;
    opacity: 0.25;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. SESSION STATE
# =========================================================

defaults = {
    "ready": False,
    "answer": None,
    "sources": [],
    "final_results": [],
    "verification_logs": [],
    "filename": None,
    "pages": [],
    "chunks": [],
    "all_chunks": [],
    "model": None,
    "index": None,
    "bm25": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 4. HEADER
# =========================================================

# =========================================================
# 4. HEADER
# =========================================================

st.caption("✦  AI DOCUMENT INTELLIGENCE")

st.title("✦ Evidentia")

st.markdown(
    "## Understand your documents. "
    ":violet[Trust your answers.]"
)

st.write(
    "Upload a PDF, ask questions, and receive answers "
    "backed by verifiable document evidence."
)

st.divider()



# =========================================================
# 5. PDF UPLOAD
# =========================================================

st.markdown(
    '<div class="section-caption">01 / DOCUMENT</div>',
    unsafe_allow_html=True
)

st.header("Upload your document")

st.write(
    "Start by uploading a PDF. Evidentia will extract its content, "
    "create searchable chunks and prepare it for questions."
)

uploaded_file = st.file_uploader(
    "Choose a PDF document",
    type=["pdf"],
    help="Upload a text-based PDF document."
)


# Detect a different uploaded document
if (
    uploaded_file is not None
    and st.session_state.ready
    and uploaded_file.name != st.session_state.filename
):
    st.session_state.ready = False
    st.session_state.answer = None
    st.session_state.sources = []
    st.session_state.final_results = []
    st.session_state.verification_logs = []


# =========================================================
# 6. PROCESS PDF
# =========================================================

if uploaded_file is not None:

    if st.button(
        "⚡ Process Document",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Extracting text, generating embeddings and building indexes..."
            ):

                pages = load_pdf(uploaded_file)

                chunks = chunk_pages(pages)

                if not chunks:
                    st.error("No readable text found in this PDF.")
                    st.stop()

                all_chunks = [
                    chunk["text"] for chunk in chunks
                ]

                model, embeddings = generate_embeddings(all_chunks)

                index = create_vector_store(embeddings)

                bm25 = create_bm25_index(all_chunks)

                # Save processed document
                st.session_state.pages = pages
                st.session_state.chunks = chunks
                st.session_state.all_chunks = all_chunks
                st.session_state.model = model
                st.session_state.index = index
                st.session_state.bm25 = bm25
                st.session_state.filename = uploaded_file.name
                st.session_state.ready = True

                # Reset previous question results
                st.session_state.answer = None
                st.session_state.sources = []
                st.session_state.final_results = []
                st.session_state.verification_logs = []

            st.success("Your document has been processed successfully!")

        except Exception as e:
            st.session_state.ready = False
            st.error(f"Document processing failed: {e}")


# =========================================================
# 7. DOCUMENT INFORMATION
# =========================================================

if st.session_state.ready:

    st.markdown("### Document overview")

    with st.container(border=True):

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Document", "PDF")

        with col2:
            st.metric("Total pages", len(st.session_state.pages))

        with col3:
            st.metric("Text chunks", len(st.session_state.chunks))

        st.markdown(
            '<p class="status-text">● Ready for questions</p>',
            unsafe_allow_html=True
        )

        st.caption(
            f"Currently processing: {st.session_state.filename}"
        )


# =========================================================
# 8. QUESTION ANSWERING
# =========================================================

if st.session_state.ready:

    st.divider()

    st.markdown(
        '<div class="section-caption">02 / ASK</div>',
        unsafe_allow_html=True
    )

    st.header("Ask your document")

    st.write(
        "Ask anything about the uploaded PDF. "
        "Evidentia will retrieve relevant information and verify the answer."
    )

    query = st.text_input(
        "Your question",
        placeholder="e.g. What are the main skills mentioned in this document?",
        key="question_input",
        label_visibility="collapsed"
    )

    if st.button(
        "Search document →",
        type="primary",
        use_container_width=True
    ):

        if query.strip():

            try:

                with st.spinner(
                    "Searching document and verifying evidence..."
                ):

                    # 1. Semantic retrieval
                    semantic_results = search_documents(
                        query,
                        st.session_state.model,
                        st.session_state.index,
                        st.session_state.all_chunks
                    )

                    # 2. Keyword retrieval
                    keyword_results = keyword_search(
                        query,
                        st.session_state.bm25,
                        st.session_state.all_chunks
                    )

                    # 3. Hybrid retrieval
                    final_results = hybrid_search(
                        semantic_results,
                        keyword_results,
                        top_k=5
                    )

                    # 4. Generate answer
                    answer = generate_claim_level_answer(
                        query,
                        final_results,
                        st.session_state.chunks
                    )

                    # 5. Verify claims
                    answer, sources, verification_logs = (
                        verify_claim_level_answer(
                            answer,
                            final_results,
                            st.session_state.chunks,
                            query
                        )
                    )

                    # 6. Save results
                    st.session_state.final_results = final_results
                    st.session_state.answer = answer
                    st.session_state.sources = sources
                    st.session_state.verification_logs = verification_logs

            except Exception as e:

                st.error(f"Question answering failed: {e}")
                st.exception(e)

        else:
            st.warning("Please enter a question first.")


# =========================================================
# 9. ANSWER DISPLAY
# =========================================================

if st.session_state.answer is not None:

    st.divider()

    st.markdown(
        '<div class="section-caption">03 / ANSWER</div>',
        unsafe_allow_html=True
    )

    st.header("Evidentia's answer")

    with st.container(border=True):

        st.markdown(
            '<div class="answer-label">✦ Evidence-backed response</div>',
            unsafe_allow_html=True
        )

        if st.session_state.answer == NO_ANSWER:

            st.warning(
                "I could not find this information in the document."
            )

        else:
            st.markdown(st.session_state.answer)


# =========================================================
# 10. VERIFIED SOURCES
# =========================================================

if st.session_state.answer is not None:

    st.markdown("### 📚 Supporting evidence")

    if st.session_state.sources:

        for i, source in enumerate(
            st.session_state.sources,
            start=1
        ):

            with st.container(border=True):

                col1, col2 = st.columns([1, 4])

                with col1:
                    st.markdown(f"**Source {i}**")
                    st.caption(f"Page {source['page']}")

                with col2:
                    st.markdown("**Evidence from document**")
                    st.write(source["quote"])

                st.caption(
                    f"Chunk ID: {source['chunk_id']}"
                )

    else:

        st.info("No verified source match was found.")


# =========================================================
# 11. RETRIEVED CHUNKS
# =========================================================

if st.session_state.final_results:

    with st.expander(
        "🔍 View retrieved document chunks",
        expanded=False
    ):

        st.caption(
            "These are the document sections retrieved "
            "before answer generation."
        )

        for result in st.session_state.final_results:

            with st.container(border=True):

                st.markdown(f"**Chunk {result['index']}**")

                strength = float(
                    result.get("retrieval_strength", 0)
                )

                st.progress(
                    min(max(strength / 100, 0.0), 1.0)
                )

                st.caption(
                    f"Retrieval strength: {strength}%"
                )

                st.write(result["text"])

                with st.expander("Retrieval details"):

                    st.write(
                        "Semantic rank:",
                        result.get("semantic_rank")
                    )

                    st.write(
                        "Keyword rank:",
                        result.get("keyword_rank")
                    )

                    st.write(
                        "RRF score:",
                        round(result.get("rrf_score", 0), 5)
                    )


# =========================================================
# 12. CLAIM VERIFICATION DETAILS
# =========================================================

if st.session_state.verification_logs:

    with st.expander(
        "🛡️ View claim verification details",
        expanded=False
    ):

        st.caption(
            "Each generated claim is checked against the retrieved document evidence."
        )

        for log in st.session_state.verification_logs:

            with st.container(border=True):

                st.write("**Claim**")
                st.write(log["claim"])

                status = log["status"]

                if status == "SUPPORTED":
                    st.success("✓ SUPPORTED")

                elif status == "PARTIAL":
                    st.warning("PARTIAL")

                else:
                    st.error(status)

                st.caption(
                    f"Verification method: {log['method']}"
                )

                if log["chunk_id"] is not None:
                    st.caption(
                        f"Supporting chunk: {log['chunk_id']}"
                    )


# =========================================================
# 13. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <h3>✦ Evidentia</h3>
        <p>Every answer. Backed by evidence.</p>
        <p style="color:gray; font-size:13px;">
            AI-powered document intelligence
        </p>
    </div>
    """,
    unsafe_allow_html=True
)