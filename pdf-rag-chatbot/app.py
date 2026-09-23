import os
import tempfile

import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄")
st.title("📄 PDF RAG Chatbot")
st.write(
    "Upload one or more PDFs, then ask questions about their content. "
    "Answers are grounded in the documents and cite the source file and page."
)

# --- API key handling ---------------------------------------------------
api_key = os.getenv("OPENAI_API_KEY") or st.sidebar.text_input(
    "OpenAI API Key", type="password", help="Set OPENAI_API_KEY in your .env, or paste it here."
)
if not api_key:
    st.info("Enter your OpenAI API key in the sidebar to get started.")
    st.stop()
os.environ["OPENAI_API_KEY"] = api_key

# --- Session state --------------------------------------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


def extract_chunks(pdf_file) -> list[dict]:
    """Extract text from a PDF and split into chunks, tagged with source metadata."""
    reader = PdfReader(pdf_file)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, separators=["\n\n", "\n", ". ", " ", ""]
    )
    records = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        for chunk in splitter.split_text(text):
            records.append(
                {"text": chunk, "source": pdf_file.name, "page": page_num}
            )
    return records


def build_vectorstore(all_records: list[dict]):
    texts = [r["text"] for r in all_records]
    metadatas = [{"source": r["source"], "page": r["page"]} for r in all_records]
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    # Fresh in-memory Chroma collection per session (no persistence needed for a demo app)
    vectorstore = Chroma.from_texts(
        texts=texts, embedding=embeddings, metadatas=metadatas,
        collection_name="pdf_rag_session",
    )
    return vectorstore


# --- Upload & ingest ------------------------------------------------------
uploaded_files = st.file_uploader(
    "Upload PDF(s)", type="pdf", accept_multiple_files=True
)

if uploaded_files:
    current_names = sorted(f.name for f in uploaded_files)
    if current_names != st.session_state.processed_files:
        with st.spinner(f"Processing {len(uploaded_files)} PDF(s)..."):
            all_records = []
            for f in uploaded_files:
                all_records.extend(extract_chunks(f))
            if not all_records:
                st.error("No extractable text found in the uploaded PDF(s).")
            else:
                st.session_state.vectorstore = build_vectorstore(all_records)
                st.session_state.processed_files = current_names
                st.success(
                    f"Indexed {len(all_records)} chunks from {len(uploaded_files)} document(s)."
                )

# --- Ask questions ----------------------------------------------------
question = st.text_input("Ask a question about your document(s):")

if question:
    if st.session_state.vectorstore is None:
        st.warning("Upload at least one PDF first.")
    else:
        with st.spinner("Retrieving and generating answer..."):
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
            source_docs = retriever.invoke(question)

            context = "\n\n".join(
                f"[Source: {d.metadata.get('source')}, page {d.metadata.get('page')}]\n{d.page_content}"
                for d in source_docs
            )
            prompt = (
                "Answer the question using ONLY the context below. "
                "If the answer isn't in the context, say you don't know.\n\n"
                f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
            )

            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
            answer = llm.invoke(prompt).content

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Sources")
        seen = set()
        for doc in source_docs:
            key = (doc.metadata.get("source"), doc.metadata.get("page"))
            if key in seen:
                continue
            seen.add(key)
            with st.expander(f"📄 {key[0]} — page {key[1]}"):
                st.write(doc.page_content)
