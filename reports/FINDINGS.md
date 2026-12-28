# Evaluation findings

The 14 original CPython tutorial chapters were indexed into 413 passages with 384-dimensional vectors.

## Original system and revised system

The first system (generator without DistilBERT span reader) achieved 13.64% exact match on its initial 22 answerable test questions. The revised reader-guided RAG achieved 36.36% exact match on that same test; because the test was inspected before revision, this is diagnostic, not an independent estimate. Both initial and revised files are retained.

## Fresh holdout

The holdout has 16 answerable questions and 6 out-of-scope questions. The hybrid retriever reached 16/16 Hit@5, compared with 14/16 lexical and 13/16 dense. This is a retrieval metric, NOT answer accuracy. RAG exact match was 7/16, mean token F1 0.5708, alias match 10/16 and gold citation rate 12/16. It answered all 16 answerable questions and abstained on all 6 external questions. These small samples do not establish generalization.

The reader and reader-guided RAG scored identically on exact match, token F1 and alias match. On this holdout the generator was accepted for 6 questions and reader fallback returned 10 spans. The FLAN-T5 generation step did not improve measured answer quality and added latency. The user can disable generation to use the faster reader baseline.

The source-matching safeguard does not prevent wrong answers. For example, the system wrongly returned "float" for the floor-division operator question. Inspect reports/qa_per_question.csv and the evidence-rich responses in reports/rag_examples.json. Better retrieval reranking, stronger answer models, calibration, claim-evidence entailment checks and independent evaluation should precede deployment.

## Metrics files

- retrieval_metrics.csv / retrieval_per_question.csv: retrieval summaries and evidence ranks.
- qa_metrics.csv / qa_per_question.csv: separately reported answer and abstention measures.
- initial/: original generator-only baseline metrics, examples and source snapshot.
- rag_examples.json: raw generations, reader span, citations and retrieval hits.
- test_log.txt: 15 automated tests passed.
