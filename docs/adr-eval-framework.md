# Evaluation Framework — Architecture Decision Record

## Date
2026-04-05

## Status
**Decided** — Proceeding with Custom Code (Option C)

---

## Context

TODO #2 from the gap analysis requires adding an evaluation framework to the IDP Azure pipeline:
> "Add evaluation framework — No retrieval precision/recall, NDCG@10, chunk QA scoring, or quality reports. Research emphasizes this heavily."

The pipeline currently has zero evaluation infrastructure. Three approaches were evaluated.

---

## Options Considered

### Option A: DSPy (v3.1.3, Stanford NLP)

**What it is:** A prompt optimization framework. Evaluation exists to serve its optimizer loop.

**Pros:**
- Future prompt optimization path (MIPROv2, BootstrapFewShot)
- LLM-as-Judge definable via `dspy.Signature` with typed outputs
- Azure OpenAI supported via `dspy.LM("azure/<deployment>")`
- Large community (~18K+ GitHub stars)

**Cons:**
- Zero built-in retrieval metrics (no P@K, R@K, NDCG, MRR, Hit@K)
- Massive dependency footprint: `litellm` pulls 50-80+ transitive deps
- No Azure AI Search retriever — must write custom adapter
- API instability: frequent breaking changes across 2.x/3.x releases
- `dspy.Evaluate` is a thin for-loop (~100 LOC) — trivial to replicate
- Only 2 built-in metrics: `answer_exact_match` and `answer_passage_match`
- Not async — `ThreadPoolExecutor` doesn't integrate cleanly with FastAPI
- Core value (prompt optimization) goes entirely unused for eval-only

**Sub-question explored: Use DSPy just for LLM-as-Judge prompts?**
- DSPy Signatures produce generic task-completion prompts, not calibrated evaluation rubrics
- A Signature docstring like "Judge whether the answer is faithful" generates a bare instruction, not a rubric with criteria definitions, edge cases, and scoring boundaries
- You'd rewrite the prompt anyway to get evaluation-quality judges
- The `openai` client + Pydantic structured outputs (already used in `rag_agent.py` for `DocumentSummary`) provides the same capability with zero new dependencies
- **Follow-up: "Extract the auto-generated prompt?"** — Fair idea, but DSPy's auto-generated prompts lack rubric specificity. For evaluation, you need explicit criteria ("faithful means every claim is directly supported by context"), not generic instructions. Writing the rubric is the valuable part.

**Verdict:** Not recommended for evaluation alone.

### Option B: Azure AI Evaluation SDK (v1.16.2)

**What it is:** Microsoft's official evaluation SDK for generative AI. Part of Azure AI Foundry ecosystem. GA since ~November 2024.

**Pros:**
- Battle-tested LLM-as-Judge evaluators: `GroundednessEvaluator` (≈ RAGAS faithfulness), `RelevanceEvaluator`, `CoherenceEvaluator`, `FluencyEvaluator`
- `DocumentRetrievalEvaluator`: computes NDCG, XDCG, Fidelity against ground-truth qrels
- NLP metrics run fully local (F1Score, ROUGE, BLEU, METEOR)
- Custom evaluators: code-based (Python functions) and prompt-based (Prompty files)
- Batch `evaluate()` API with JSONL datasets
- Azure AI Foundry dashboard integration (optional)
- Project already has `FoundrySettings` with `project_endpoint`

**Cons:**
- No Precision@K, Recall@K, MRR — still need custom code
- No citation accuracy or abstention detection
- Uses 1-5 Likert scale — our critic recommended binary/ternary (less noise)
- `promptflow-core` transitive dependency — potential Pydantic v2 conflict risk
- No direct Azure AI Search integration — evaluators take plain string inputs
- Some evaluators still in preview
- Only OpenAI-family models as judges through SDK config

**Verdict:** Partial fit. Strong for LLM-as-Judge answer quality, but gaps in IR metrics and dependency risk.

### Option C: Custom Code ✅ (Selected)

**What it is:** Write evaluation framework from scratch using existing project dependencies.

**Pros:**
- Zero new dependencies — IR metrics are ~50 LOC of pure math
- Full control: binary/ternary labels, custom rubrics, exact metrics TODO specifies
- Direct integration with existing `QueryService`, `RetrievalResult`, `openai` client
- API stability: own code, own control
- Async-compatible with FastAPI
- Testable: pure functions for IR metrics

**Cons:**
- Must write LLM-as-Judge prompts from scratch (~1 day)
- No pre-validated judge prompts (mitigated by explicit rubric design)
- No dashboard (JSON + console reports as planned)

**Verdict:** Best fit for requirements. Maximum control, minimum risk.

---

## Decision

**Custom Code (Option C)** with a clear door open to adopt Azure AI Evaluation SDK later if needed.

### Rationale:
1. TODO specifically calls for retrieval precision/recall, NDCG@10 — pure Python math, no framework needed
2. LLM-as-Judge prompts are well-documented patterns — writing rubrics is ~1 day
3. Zero dependency risk — no `promptflow-core` / `litellm` conflicts
4. Binary/ternary scoring as critic recommended (less noise than 1-5 scales)
5. Perfect integration with existing `QueryService` and `RetrievalResult`
6. Adding Azure AI Eval SDK's Groundedness evaluator later is additive, not a rewrite

### Future optimization path:
- DSPy can be adopted later specifically for prompt optimization (MIPROv2) once the eval framework produces reliable scores
- The eval dataset format (JSONL with questions + ground truth) is trivially convertible to DSPy's `dspy.Example` format
- Sequence: eval framework first → reliable metrics → then optimize against those metrics

---

## How Eval Results Drive Optimization

The eval framework doesn't auto-fix — it tells you **what** to fix and **validates whether your fix worked**.

### Feedback loop:
```
Run eval → Identify failing slices → Diagnose root cause → Apply fix → Re-run eval → Compare
```

### Metric → Root Cause → Optimization Lever:

| Metric failure | Root cause signal | Optimization lever |
|---|---|---|
| Low Recall@K | Missing relevant chunks | Smaller chunk size, more overlap, increase `top_k`, query expansion |
| Low Precision@K | Too many irrelevant chunks | Decrease `top_k`, add reranker score threshold, tighter semantic config |
| Low NDCG@10 | Right chunks, wrong ranking | Tune hybrid weights (BM25 vs vector), add dedicated reranker (TODO #8) |
| Low MRR | First relevant result buried | Ranking problem — same levers as NDCG |
| Low Faithfulness | Hallucination | Strengthen RAG_INSTRUCTIONS grounding, lower temperature |
| Low Relevance | Off-topic answers | Fix retrieval upstream, refine system prompt |
| Low Completeness | Partial answers | Increase `top_k`, improve chunking to keep related info together |
| Low Citation Accuracy | Wrong sources cited | Fix reference propagation in retrieval pipeline |

### Slice-based diagnosis (the key insight):

Global averages hide problems. Per-slice breakdowns reveal *where* to invest:

```
Slice: tables     → NDCG 0.3  → table-aware chunking needed
Slice: OCR/image  → Recall 0.4 → vision pipeline improvements
Slice: multi-hop  → MRR 0.2   → query decomposition / parent-child retrieval
Slice: simple-qa  → NDCG 0.9  → working fine, don't touch
```

### What's automatable vs. needs judgment:

| Step | Automatable? |
|---|---|
| Run eval + produce report | ✅ Yes — the framework |
| Compare two reports | ✅ Yes — JSON diff |
| Param sweeps (top_k, chunk_size) | ✅ Yes — loop + eval runner |
| Diagnose root cause from slices | ⚠️ Partially |
| Choose architectural fix | ❌ Engineering judgment |
| Prompt optimization | ⚠️ DSPy MIPROv2 (future) |

---

## References

- Research: `intelligent-document-processing-research.md` (Section M-6: Chunking Evaluation Frameworks)
- Review: `intelligent-document-processing-research-review.md` (Lines 212-225, 414, 1605)
- Critic feedback: Phase 0 trace model, binary/ternary scoring, separate hybrid vs KB eval
- DSPy: v3.1.3, https://github.com/stanfordnlp/dspy, arXiv:2310.03714
- Azure AI Eval SDK: v1.16.2, https://pypi.org/project/azure-ai-evaluation/
