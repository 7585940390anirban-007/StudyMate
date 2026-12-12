import numpy as np
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="StudyMate", page_icon="📚")


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def read_pdf(file):
    reader = PdfReader(file)
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def make_chunks(pages, size=120, overlap=30):
    chunks = []
    step = size - overlap
    for page_no, text in pages:
        words = text.split()
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + size])
            if len(piece.split()) >= 15:
                chunks.append({"page": page_no, "text": piece})
    return chunks


@st.cache_data(show_spinner="Reading and indexing your notes...")
def build_index(file_bytes, name):
    import io
    pages = read_pdf(io.BytesIO(file_bytes))
    chunks = make_chunks(pages)
    if not chunks:
        return chunks, None
    model = load_model()
    vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, np.array(vectors)


def search(query, chunks, vectors, k=3):
    q = load_model().encode([query], normalize_embeddings=True)[0]
    scores = vectors @ q
    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top]


st.title("📚 StudyMate")
st.caption("Upload your notes (PDF) and ask questions. Answers come with page numbers.")

upload = st.file_uploader("Upload a PDF", type="pdf")

if upload:
    chunks, vectors = build_index(upload.getvalue(), upload.name)
    if vectors is None:
        st.error("No readable text found. This may be a scanned PDF.")
    else:
        st.success(f"Indexed {len(chunks)} sections from {upload.name}")
        question = st.text_input("Ask a question about your notes")
        if question:
            for chunk, score in search(question, chunks, vectors):
                with st.container(border=True):
                    st.markdown(f"**Page {chunk['page']}**  ·  match {score:.0%}")
                    st.write(chunk["text"])
