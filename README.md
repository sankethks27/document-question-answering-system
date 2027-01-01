# Phase 21 — Project 21: Document Question-Answering System

## Mermaid-Diagram-Flow-Chart

<img width="960" height="1752" alt="image" src="https://github.com/user-attachments/assets/c2fc9666-96dd-4455-a1f7-3707cef11343" />

## Project Results

### Document Question-Answering Application

![RAG Application](reports/figures/09_document_qa_overview.png)

## Streamlit Live Application

https://sanketh-document-rag.streamlit.app/

**Goal:** Answer natural-language questions from real source documents with inspectable evidence. Learn RAG, document ingestion, embeddings, vector databases, Transformer extractive QA, local generation, benchmark design and failure analysis.

## What is bundled

- 14 unmodified chapter sources from the official CPython 3.12.10 tutorial, pinned to the release tag; original PSF license; source URLs and SHA-256 manifest.
- Cleaned, line-cited chunks (JSONL), an exact cosine similarity FAISS index, SQLite metadata, NumPy embedding matrix and fitted TF-IDF lexical index.
- Actual pretrained quantized ONNX models: all-MiniLM-L6-v2, FLAN-T5-small and DistilBERT SQuAD. All model files/tokenizers are included, with model cards and Apache 2.0 license. No downloaded weights or API key needed after installing dependencies.
- Executable Python package, browser application, benchmark, tests, executed notebook, HTML report, dashboard, raw results and initial system results.

## Quick start on Windows (PowerShell)

Extract the ZIP, open the project folder in VS Code, and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.ask --question "Which module creates Python virtual environments?"
.\.venv\Scripts\python.exe -m src.web_app
```

Open http://127.0.0.1:8501 in your browser. Stop the server with Ctrl+C. The app binds to localhost only, does not send documents or questions to a remote service, and does not require Streamlit or any API key. The first query may take longer while models initialize. Python 3.12 and an x86-64 CPU with AVX2 are recommended (ONNX CPU inference); allow ~2GB free RAM and internet for package installation. Other OSs: use `python3 -m venv .venv` and `./.venv/bin/python`.

## Jupyter notebook

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Open `notebooks/Document_Question_Answering.ipynb`. The notebook already contains actual outputs; use Run All Cells to reproduce the demonstrations. Notebook and generated HTML are included.

## Command-line examples

```powershell
.\.venv\Scripts\python.exe -m src.ask --question "Which collection is recommended for a queue?" --method hybrid
.\.venv\Scripts\python.exe -m src.ask --question "What does pass do?" --extractive
.\.venv\Scripts\python.exe -m src.ask --question "Who won the FIFA World Cup in 2022?" --json
```

The extractive option uses DistilBERT only; the default also calls FLAN-T5. Search choices: lexical, dense and hybrid. Citations include chapter, heading, inclusive source line range, text and original source URL. Retrieval scores are ranking signals, **not calibrated correctness probabilities**.

## Your own documents

Put English-language, text-bearing PDF, RST, UTF-8 TXT or Markdown files into a separate folder (subfolders are supported). Scanned/image-only PDF pages are skipped; OCR is not implemented. Source coordinates for PDFs are page and extracted-text line numbers, not printed line numbers. Do not run arbitrary code from documents.

```powershell
.\.venv\Scripts\python.exe -m src.build_index --documents ./my_documents --index ./my_index
.\.venv\Scripts\python.exe -m src.web_app --index ./my_index --threshold 0.30
```

Use this separate index rather than replacing the benchmark. The custom threshold is only a starting point; create independent answerable/unanswerable development questions to calibrate it. The included threshold was calibrated on the Python corpus only. Search and generation are English-first and single-turn. No OCR, live web search, access controls for sharing or multi-document reasoning guarantees.

## Pipeline

1. Load documents; preserve heading/source/page/line ranges. Split into overlapping windows of at most 118 words, overlap 24 words, inside sections. RST formatting is lightly cleaned; snippets flatten whitespace.
2. MiniLM produces 384-dimensional mean-pooled, L2-normalized embeddings (maximum 256 tokens). FAISS IndexFlatIP saves exact dense similarity, SQLite stores aligned chunk metadata, TF-IDF lexical word n-grams support comparison.
3. Search dense cosine and TF-IDF, combine using reciprocal-rank fusion (RRF, constant 60). Compare with lexical and dense alone. The highest candidate cosine is checked against a dev-only threshold.
4. DistilBERT SQuAD extracts an answer span from the top candidate passages; rank-normalized span logits plus a small rank penalty choose a candidate. Scores are not calibrated.
5. FLAN-T5-small gets the question, exact candidate span and source passage. Its greedy output is accepted only when normalized generated text occurs in the candidate passage and includes the reader span. Otherwise return the reader span. An exact match gives provenance, *not* semantic correctness.
6. Return answer, cited source and raw generation (JSON), or abstain when the retrieval gate fails.

## Benchmark and honest interpretation

Hand-authored English question set: 12 development (6 answerable, 6 external), 30 initial test (22 answerable, 8 external), and 22 fresh holdout (16 answerable, 6 external). The initial generator lacked a span reader and was weak; its original outputs remain in reports/initial. The reader was added after examining that test. Consequently the revised 30-question result is diagnostic, while the new holdout evaluates the frozen revision. Both sets are small, same-domain and manually authored, not representative of all questions. The gate is configured using the development set only. No fine-tuning on this corpus occurred.

Gold evidence is defined by source file, section and anchor phrase; overlapping relevant passages can have multiple chunk IDs. Hit@k is the fraction with at least one gold chunk in top k; recall@5 averages the fraction of each annotated gold set retrieved; MRR@5 averages reciprocal first relevant rank (zero if missing). Gold citation means a cited chunk belongs to this annotated set. Exact match compares normalized short answer aliases; token F1 measures overlap; alias match checks whether the answer includes a reference alias (can be spuriously high and is not semantic accuracy). All answer metrics use answerable questions only; the unanswerable rejection metric is separate. Latency is measured on the builder's CPU and varies. The closed-book comparison is deliberately not grounded, so its citation and out-of-scope rejection rates are zero.

The generator may still be wrong even if exact text occurs in a source. DistilBERT SQuAD is trained for answerable passages and can extract incorrect spans; the relevance gate does not prove unanswerability. The small FLAN-T5-small is a compact instruction-tuned encoder-decoder language model, not a modern multi-billion-parameter general-purpose LLM. The project is educational, not a production-quality assistant. Never treat embedded text as trusted instructions; prompt injection defenses are partial, not a security boundary. Human source review is important.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m src.retrieve
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe -m src.visualize
.\.venv\Scripts\python.exe -m src.build_notebook
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run all build steps with `python run_project.py`. Model and index inputs are already present. On a trusted copy, Python joblib stores the lexical vectorizer/matrix (do not load untrusted serialized indexes). The offline index is a FAISS vector database/index plus a SQLite metadata database. It is not a distributed managed vector database (e.g. Pinecone). For larger corpora, consider approximate indexing, metadata filters, access control, incremental updates, model monitoring and retrieval evaluation.

## Sources

- CPython tutorial: https://docs.python.org/3.12/tutorial/ ; exact files: https://github.com/python/cpython/tree/v3.12.10/Doc/tutorial ; copyright/PSF license in data/original.
- MiniLM: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 ; Apache 2.0.
- FLAN-T5-small: https://huggingface.co/google/flan-t5-small ; quantized conversion https://huggingface.co/Xenova/flan-t5-small ; Apache 2.0.
- DistilBERT SQuAD: https://huggingface.co/distilbert/distilbert-base-cased-distilled-squad ; quantized conversion https://huggingface.co/Xenova/distilbert-base-cased-distilled-squad ; Apache 2.0.
- RAG architecture: Lewis et al., 2020, https://arxiv.org/abs/2005.11401.
- FAISS: https://github.com/facebookresearch/faiss.

See data/source_manifest.json for pinned source URLs and hashes. The original source content is retained under the upstream license; the code in this portfolio is an educational original implementation.
