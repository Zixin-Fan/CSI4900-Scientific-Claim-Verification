"""
Shared helper functions for loading SciFact and evaluating retrieval methods.

These functions are used by the BM25, embedding-based, and hybrid retrieval
notebooks, so that all retrieval methods are evaluated in exactly the same way.
The evaluation metrics are explained in the BM25 notebook (Retrieval Evaluation).

References:
- Manning, Raghavan & Schutze (2008). Introduction to Information Retrieval, Ch. 8.
- Voorhees (1999). The TREC-8 Question Answering Track Report.
- Jarvelin & Kekalainen (2002). Cumulated Gain-Based Evaluation of IR Techniques.
"""
import json
import math

import pandas as pd


def load_jsonl(file_path):
    """Load a JSONL file into a list of dictionaries."""
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_relevant_docs(claim, relevance="evidence"):
    """
    Return the set of relevant document IDs for a claim.

    relevance="evidence": documents listed in the evidence field.
    relevance="cited": documents listed in cited_doc_ids.
    """
    if relevance == "cited":
        return {str(doc_id) for doc_id in claim["cited_doc_ids"]}
    return {str(doc_id) for doc_id in claim["evidence"].keys()}


def evaluate_retrieval(retrieve_fn, claims, relevance="evidence",
                       ks=(1, 3, 5, 10, 20, 50, 100)):
    """
    Evaluate a retrieval function on a list of claims.

    retrieve_fn(claim_text, top_k) must return a ranked list of dictionaries
    with a "doc_id" key. Returns the averaged metrics, the per-claim metrics,
    and the ranked document IDs of each claim.
    """
    max_k = max(ks)
    rows = []
    run = {}

    for claim in claims:
        relevant = get_relevant_docs(claim, relevance)
        # Skip claims without relevant documents.
        if not relevant:
            continue
        ranked = [r["doc_id"] for r in retrieve_fn(claim["claim"], top_k=max_k)]
        run[claim["id"]] = ranked
        row = {"claim_id": claim["id"], "n_relevant": len(relevant)}

        # Recall@k: fraction of relevant documents in the top k.
        for k in ks:
            row[f"Recall@{k}"] = len(relevant & set(ranked[:k])) / len(relevant)

        # Reciprocal rank of the first relevant document (0 if not retrieved).
        first_rank = next(
            (i for i, doc_id in enumerate(ranked, start=1) if doc_id in relevant),
            None,
        )
        row["first_relevant_rank"] = first_rank
        row["RR"] = 1 / first_rank if first_rank else 0.0

        # nDCG@10 with binary relevance.
        dcg = sum(1 / math.log2(i + 1)
                  for i, doc_id in enumerate(ranked[:10], start=1)
                  if doc_id in relevant)
        idcg = sum(1 / math.log2(i + 1)
                   for i in range(1, min(len(relevant), 10) + 1))
        row["nDCG@10"] = dcg / idcg

        # P@10: fraction of the top 10 documents that are relevant.
        row["P@10"] = len(relevant & set(ranked[:10])) / 10

        # Average precision over the retrieved list.
        hits, precision_sum = 0, 0.0
        for i, doc_id in enumerate(ranked, start=1):
            if doc_id in relevant:
                hits += 1
                precision_sum += hits / i
        row["AP"] = precision_sum / len(relevant)

        rows.append(row)

    per_claim = pd.DataFrame(rows)
    metric_cols = [f"Recall@{k}" for k in ks] + ["RR", "nDCG@10", "P@10", "AP"]
    summary = (per_claim[metric_cols].mean()
               .rename({"RR": "MRR", "AP": "MAP"}))
    summary["Claims"] = len(per_claim)
    return summary, per_claim, run