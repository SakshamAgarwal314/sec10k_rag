# Retrieval Evaluation

`question_bank.json` contains 50 manually curated questions grounded in the
locally processed Amazon 2025 and Microsoft 2026 10-K filings.

Each question includes the search filters and gold chunk IDs needed to evaluate
retrieval. The gold labels were selected from the source filing text, not copied
from the retriever's rankings. This avoids evaluating the system against its own
predictions.

The labels are specific to the current paragraph-aware chunking configuration:

- 300 target words per chunk
- 50 words of overlap

If the filings are parsed again with materially different text or the chunking
configuration changes, review and relabel the question bank before reporting
metrics.

Planned metrics:

- Hit@5: percentage of questions with at least one gold chunk in the top five
- Recall@5: percentage of all labeled gold chunks retrieved in the top five
- MRR: reciprocal rank of the first gold chunk
- Cross-company coverage: percentage of comparison questions retrieving a gold
  chunk for every requested company

Do not report answer accuracy or citation accuracy from this file alone; those
require separate human labels for generated answers and claims.

Run the retrieval baseline with:

```bash
python scripts/evaluate_retrieval.py
```

The command evaluates all questions at `k=5`, prints the aggregate metrics, and
saves per-question rankings to `evals/results/retrieval_baseline.json`. Use
`--top-k` or `--output` to change those defaults.
