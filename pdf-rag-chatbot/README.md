# 📄 PDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) application that lets you upload one or
more PDFs and ask natural-language questions about their content. Answers are
grounded strictly in the uploaded documents and cite the exact source file and
page they came from.

## Features

- **Multi-PDF upload** — index and query across multiple documents at once
- **Source citations** — every answer shows which file and page it was drawn
  from, with the retrieved passage available to expand and verify
- **Grounded answers** — the model is instructed to answer only from retrieved
  context and say "I don't know" when the answer isn't in the documents,
  reducing hallucination
- **Evaluated retrieval quality** — a repeatable eval script scores answer
  correctness against a test question set (see [Evaluation](#evaluation) below)

## Tech stack

- **Streamlit** — UI
- **pypdf** — PDF text extraction
- **LangChain** (`langchain-text-splitters`, `langchain-openai`, `langchain-chroma`) — chunking, embeddings, and LLM orchestration
- **ChromaDB** — vector storage and similarity search
- **OpenAI API** (`text-embedding-3-small`, `gpt-4o-mini`) — embeddings and answer generation

## How it works

1. Each uploaded PDF is parsed page-by-page with `pypdf`.
2. Page text is split into overlapping chunks (`RecursiveCharacterTextSplitter`), each tagged with its source filename and page number.
3. Chunks are embedded (`text-embedding-3-small`) and stored in an in-memory ChromaDB collection for the session.
4. On a question, the top-k most similar chunks are retrieved and passed as context to `gpt-4o-mini`, which is instructed to answer only from that context.
5. The answer is displayed alongside an expandable list of its source chunks (file + page).

## Setup

```bash
git clone https://github.com/NehalNadipalli/pdf-rag-chatbot.git
cd pdf-rag-chatbot
pip install -r requirements.txt
streamlit run app.py
```

Paste your OpenAI API key into the sidebar when the app opens, or set it as an
environment variable before launching:

```bash
export OPENAI_API_KEY="sk-..."
streamlit run app.py
```

## Evaluation

`eval.py` reuses the app's actual pipeline (no mocking) to run a fixed set of
questions against a test PDF and score each answer with a keyword/substring
match against an expected fact. This isn't a fancy LLM-graded eval — it's a
simple, transparent check that's easy to read and re-run.

```bash
export OPENAI_API_KEY="sk-..."
python3 eval.py
```

**Latest result:** 15/15 (100%) on a 15-question test set run against the
project's own resume PDF, covering certifications, project metrics, tech
stack, and education details. Full per-question results (question, generated
answer, pass/fail, cited sources) are in [`eval_results.json`](./eval_results.json).

To test against a different document, edit `TEST_PDF_PATH` and `TEST_CASES`
at the top of `eval.py`.

## Possible future improvements

- Conversational memory (multi-turn follow-up questions)
- Local/open-source embedding model as a cost-free alternative to the OpenAI API
- LLM-graded evaluation in addition to keyword matching, for more nuanced scoring
- Persistent (disk-backed) vector storage instead of a per-session in-memory collection

## License

MIT
