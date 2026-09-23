"""
Simple retrieval/answer-quality evaluation for the PDF RAG chatbot.

Usage:
    1. Edit TEST_PDF_PATH to point at a PDF you want to test against.
    2. Fill in TEST_CASES with real questions and the expected answer
       (or a key fact that must appear in the answer) for that PDF.
    3. Run: python eval.py
    4. It prints a pass/fail per question, a final accuracy score, and
       writes results to eval_results.json — cite that score on your resume.

This is intentionally simple (keyword/substring match + optional manual
review), not a fancy LLM-graded eval. That's fine for a portfolio project:
it shows you *measured* your pipeline, which is what matters.
"""

import json
import os

from app import extract_chunks, build_vectorstore  # reuse the real pipeline
from langchain_openai import ChatOpenAI

# --- 1. Point this at a real PDF -----------------------------------------
TEST_PDF_PATH = "Nehal_Nadipalli_Resume (2).pdf"

# --- 2. Fill in real question/answer pairs for that PDF -------------------
# "must_contain" is a lowercase substring/keyword that should appear in a
# correct answer. Keep it forgiving (e.g. a number, a name, a key term).
TEST_CASES = [
    {"question": "What certification does this person hold?", "must_contain": "snowpro"},
    {"question": "When was the SnowPro Core certification issued?", "must_contain": "aug"},
    {"question": "What programming languages does this person know?", "must_contain": "python"},
    {"question": "What cloud provider is used in the e-commerce pipeline project?", "must_contain": "aws"},
    {"question": "How many synthetic records was the pipeline load-tested against?", "must_contain": "1,000,000"},
    {"question": "What was the load time achieved in the load test?", "must_contain": "3.3"},
    {"question": "What tool is used for change-data-capture in the pipeline project?", "must_contain": "streams"},
    {"question": "What vector database is used in the PDF RAG chatbot project?", "must_contain": "chromadb"},
    {"question": "What library is used for PDF text extraction in the RAG chatbot?", "must_contain": "pypdf"},
    {"question": "What interface framework is used for the RAG chatbot's UI?", "must_contain": "streamlit"},
    {"question": "What university did this person get their master's degree from?", "must_contain": "concordia"},
    {"question": "What was the GPA in the master's program?", "must_contain": "3.43"},
    {"question": "What is this person's bachelor's degree in?", "must_contain": "electronics"},
    {"question": "What data modeling techniques are listed?", "must_contain": "data vault"},
    {"question": "How many behavioral customer segments does the RFM model create?", "must_contain": "five"},
]


class FileWrapper:
    """Lets a plain file path be read the same way Streamlit's UploadedFile is."""

    def __init__(self, path):
        self.name = os.path.basename(path)
        self._path = path

    def __getattr__(self, item):
        return getattr(open(self._path, "rb"), item)

    def read(self, *args, **kwargs):
        with open(self._path, "rb") as f:
            return f.read(*args, **kwargs)

    def seek(self, *args, **kwargs):
        pass


def run_eval():
    if not os.path.exists(TEST_PDF_PATH):
        raise FileNotFoundError(
            f"Set TEST_PDF_PATH to a real PDF (got missing path: {TEST_PDF_PATH})"
        )

    print(f"Indexing {TEST_PDF_PATH}...")
    # pypdf's PdfReader accepts a path directly, so pass it straight through
    records = extract_chunks(open(TEST_PDF_PATH, "rb"))
    vectorstore = build_vectorstore(records)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    results = []
    correct = 0
    for i, case in enumerate(TEST_CASES, start=1):
        source_docs = retriever.invoke(case["question"])
        context = "\n\n".join(
            f"[Source: {d.metadata.get('source')}, page {d.metadata.get('page')}]\n{d.page_content}"
            for d in source_docs
        )
        prompt = (
            "Answer the question using ONLY the context below. "
            "If the answer isn't in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {case['question']}\n\nAnswer:"
        )
        answer = llm.invoke(prompt).content
        passed = case["must_contain"].lower() in answer.lower()
        correct += passed
        results.append(
            {
                "question": case["question"],
                "answer": answer,
                "expected_keyword": case["must_contain"],
                "passed": passed,
                "sources": [
                    f"{d.metadata.get('source')} p.{d.metadata.get('page')}"
                    for d in source_docs
                ],
            }
        )
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] Q{i}: {case['question']}")
        if not passed:
            print(f"       got: {answer[:150]}...")

    accuracy = correct / len(TEST_CASES) if TEST_CASES else 0
    print(f"\nAccuracy: {correct}/{len(TEST_CASES)} ({accuracy:.0%})")

    with open("eval_results.json", "w") as f:
        json.dump({"accuracy": accuracy, "results": results}, f, indent=2)
    print("Full results written to eval_results.json")


if __name__ == "__main__":
    run_eval()
