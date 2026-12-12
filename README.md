# StudyMate
Semantic search over your own PDF notes. Upload a PDF, ask in plain language, get relevant passages with page numbers. Built with Python, Streamlit and sentence-transformers.
# StudyMate 📚

Semantic search over your own notes. Upload a PDF, ask a question in plain
language, and get the most relevant passages with page numbers.

**Live demo:** https://studymate-anirban.streamlit.app

## How it works
1. PDF text is extracted page by page (`pypdf`).
2. Text is split into overlapping chunks.
3. Each chunk is embedded with `all-MiniLM-L6-v2` (sentence-transformers).
4. Your question is embedded the same way, and the closest chunks are
   returned using cosine similarity.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Roadmap
- [ ] LLM-written answers on top of retrieved passages
- [ ] Multiple PDFs and subjects
- [ ] Save indexes so re-uploads are instant
- [ ] Evaluation: retrieval accuracy on a small question set
