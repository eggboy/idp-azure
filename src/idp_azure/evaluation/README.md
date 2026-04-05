# RAG Evaluation Framework

Measures retrieval quality and answer quality for the IDP Azure RAG pipeline. Produces reproducible, actionable reports that tell you **what** to fix and **where** the system fails.

## Quick Start

```bash
# Retrieval-only evaluation (no Azure OpenAI needed for judges)
uv run python -m idp_azure.evaluation \
  --dataset data/eval/sample_dataset.jsonl \
  --no-judges --no-correctness

# Full evaluation (requires Azure OpenAI + Azure AI Search)
uv run python -m idp_azure.evaluation \
  --dataset data/eval/sample_dataset.jsonl \
  --output report.json

# Knowledge base mode
uv run python -m idp_azure.evaluation \
  --dataset data/eval/sample_dataset.jsonl \
  --mode knowledge_base \
  --output report.json
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset` | *(required)* | Path to JSONL evaluation dataset |
| `--output`, `-o` | None | Path to save JSON report |
| `--mode` | `hybrid` | Search mode: `hybrid` or `knowledge_base` |
| `--top-k` | `10` | Number of retrieval results |
| `--no-judges` | False | Skip LLM-as-Judge evaluation (retrieval metrics only) |
| `--no-retrieval` | False | Skip retrieval (for testing reporters with pre-computed traces) |
| `--no-correctness` | False | Skip embedding-based answer correctness |
| `--judge-model` | `gpt-4o-mini` | Override judge model deployment name |

### Environment Variables

Retrieval requires standard Azure AI Search credentials (already configured for the main app). LLM judges require Azure OpenAI:

| Variable | Required For |
|----------|-------------|
| `AZURE_SEARCH_ENDPOINT` | Retrieval |
| `AZURE_SEARCH_INDEX_NAME` | Retrieval |
| `AZURE_SEARCH_ADMIN_KEY` | Retrieval |
| `AZURE_OPENAI_ENDPOINT` | LLM judges + answer correctness |
| `AZURE_OPENAI_API_KEY` | LLM judges + answer correctness |

---

## What We Evaluate

The framework evaluates two dimensions independently — **retrieval quality** (did we find the right documents?) and **answer quality** (is the generated answer good?). This follows the industry-standard component evaluation approach recommended by RAGAS, TruLens, and Microsoft.

### Retrieval Metrics (IR)

Classic information retrieval metrics computed against ground-truth relevant chunks. These are **pure math** — deterministic, free, and require no LLM calls.

| Metric | What It Measures | Formula | Range |
|--------|-----------------|---------|-------|
| **Precision@K** | Fraction of top-K results that are relevant | `\|retrieved ∩ relevant\| / K` | 0.0–1.0 |
| **Recall@K** | Fraction of relevant items found in top-K | `\|retrieved ∩ relevant\| / \|relevant\|` | 0.0–1.0 |
| **NDCG@K** | Ranking quality — are the best results at the top? | Normalized Discounted Cumulative Gain with graded relevance | 0.0–1.0 |
| **MRR** | Reciprocal rank of the first relevant result | `1 / rank_of_first_relevant` | 0.0–1.0 |
| **Hit@K** | Did we find *any* relevant result in top-K? | Binary: 1.0 if yes, 0.0 if no | 0.0 or 1.0 |
| **Average Precision** | Mean of precision at each relevant position | Rank-weighted precision | 0.0–1.0 |

**NDCG uses graded relevance** when `relevance_grades` are provided in the dataset (e.g., `{"chunk-042": 3, "chunk-043": 1}`). This captures that some chunks are more relevant than others. When grades are absent, binary relevance (1 for relevant, 0 for not) is used.

**Doc-level vs chunk-level**: Metrics are computed at chunk granularity (matching `relevant_chunk_ids`). To evaluate document-level retrieval ("did we find the right file?"), annotate `relevant_doc_ids` in your dataset.

### Answer Quality (LLM-as-Judge)

Three LLM judges evaluate different dimensions of answer quality. Each uses structured output with chain-of-thought reasoning before labeling (the G-Eval pattern). The judge model defaults to `gpt-4o-mini` to avoid self-preference bias when the generator uses `gpt-4o`.

#### Faithfulness — Is the answer grounded in retrieved context?

- **Labels**: `FAITHFUL` / `NOT_FAITHFUL`
- **Inputs**: question + answer + retrieved context (does NOT see expected answer — prevents contamination)
- **Method**: RAGAS-style claim extraction → per-claim verification. Extracts atomic claims from the answer, then checks each against the retrieved context.
- **Score**: Fraction of supported claims (0.0–1.0)
- **Output includes**: List of claims with `{text, supported}` for debugging which specific claims failed

Example output:
```json
{
  "metric": "faithfulness",
  "label": "NOT_FAITHFUL",
  "score": 0.67,
  "reasoning": "2 of 3 claims are supported. Claim about Q4 revenue is not in the context.",
  "claims": [
    {"text": "Revenue was $4.2 billion", "supported": true},
    {"text": "Growth was 12% year-over-year", "supported": true},
    {"text": "Q4 revenue exceeded $1.2 billion", "supported": false}
  ]
}
```

#### Relevance — Does the answer address the question?

- **Labels**: `RELEVANT` / `PARTIAL` / `IRRELEVANT`
- **Inputs**: question + answer
- **Score**: 1.0 / 0.5 / 0.0
- An answer that correctly says "I don't know" IS relevant (it addresses the question honestly)

#### Completeness — Does the answer cover the expected information?

- **Labels**: `COMPLETE` / `PARTIAL` / `INCOMPLETE`
- **Inputs**: question + answer + expected answer (this judge CAN see gold answer)
- **Score**: 1.0 / 0.5 / 0.0
- Additional correct information beyond the expected answer does not reduce the score

### Answer Correctness

Embedding-based cosine similarity between the generated answer and the ground-truth expected answer. Uses `text-embedding-3-large`.

- **Score**: 0.0–1.0 (continuous)
- **Complements** faithfulness (grounded in context?) and completeness (covers key points?) with a semantic similarity signal
- Catches cases where an answer is faithful and relevant but factually wrong

### Code-Based Checks

These require no LLM calls.

#### Abstention Detection

Detects when the system correctly says "I don't know" by matching against 15 common abstention phrases (e.g., "I cannot find", "no relevant information", "not mentioned in the documents"). Used to evaluate no-answer questions — the system should abstain when the corpus doesn't contain the answer.

#### Citation Accuracy

Extracts file references from the answer (patterns: `[file.pdf]`, `Source: file.pdf`, `(file.pdf, page 3)`) and checks whether each cited source is in the retrieved document set. Returns:

```json
{
  "citations_found": 3,
  "citations_valid": 2,
  "accuracy": 0.67,
  "invalid_citations": ["nonexistent-doc.pdf"]
}
```

---

## Evaluation Dataset Format

The dataset is a JSONL file — one JSON object per line. See `data/eval/sample_dataset.jsonl` for examples.

### Required Fields

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique question identifier |
| `question` | string | The query to evaluate |
| `expected_answer` | string | Ground-truth reference answer (empty string for no-answer questions) |
| `relevant_chunk_ids` | string[] | Ground-truth relevant chunk IDs for IR metrics |
| `relevant_doc_ids` | string[] | Ground-truth relevant source file names |

### Optional Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `relevance_grades` | dict[str, int] | `{}` | Chunk ID → relevance grade (0–3) for graded NDCG |
| `question_type` | string | `"simple-qa"` | Slice tag for per-type metric breakdowns |
| `conversation_history` | list[dict] | `[]` | Prior conversation turns for multi-turn evaluation |
| `corpus_version` | string | `""` | Index snapshot identifier for reproducibility |

### Question Types (Slice Tags)

Use these to break down metrics by failure mode:

| Tag | When to Use |
|-----|------------|
| `simple-qa` | Single-fact questions with a clear answer |
| `table` | Questions about tabular data |
| `multi-hop` | Questions requiring information from multiple chunks or documents |
| `ocr` | Questions about content extracted via OCR (potentially noisy) |
| `image` | Questions about image-described content |
| `no-answer` | Questions where the corpus does not contain the answer |

### Example Entry

```json
{
  "id": "q006",
  "question": "Can you elaborate on the R&D budget allocation mentioned earlier?",
  "expected_answer": "Contoso allocated $620M to R&D in FY2024, with 45% to AI/ML, 30% to cloud, and 25% to security.",
  "relevant_chunk_ids": ["chunk-091", "chunk-092"],
  "relevant_doc_ids": ["annual-report-2024.pdf"],
  "relevance_grades": {"chunk-091": 3, "chunk-092": 2, "chunk-090": 1},
  "question_type": "simple-qa",
  "conversation_history": [
    {"role": "user", "content": "Tell me about Contoso's financial highlights for FY2024."},
    {"role": "assistant", "content": "Contoso had a strong FY2024 with $4.2B in revenue."}
  ]
}
```

---

## Reports

### Console Report

Printed to stdout after every run:

```
═══════════════════════════════════════════════════════
Evaluation Report — a1b2c3d4
═══════════════════════════════════════════════════════
Dataset:     data/eval/dataset.jsonl
Search Mode: hybrid
Questions:   25
Timestamp:   2026-04-05T10:30:00+00:00

── Global Metrics ─────────────────────────────────────
  precision@10             0.700
  recall@10                0.850
  ndcg@10                  0.780
  mrr                      0.900
  hit@10                   1.000
  faithfulness             0.650
  relevance                0.800
  completeness             0.750
  answer_correctness       0.820

── Metrics by Slice ────────────────────────────────────
  simple-qa (10 questions)
    precision@10: 0.800  recall@10: 0.900  ndcg@10: 0.850
  table (5 questions)
    precision@10: 0.500  recall@10: 0.700  ndcg@10: 0.600
  multi-hop (5 questions)
    precision@10: 0.600  recall@10: 0.750  ndcg@10: 0.680

── Worst Performing Questions ──────────────────────────
  q-03   [table     ] ndcg@10=0.200  faithfulness=0.000
  q-07   [multi-hop ] ndcg@10=0.350  faithfulness=0.500
  q-12   [ocr       ] ndcg@10=0.400  faithfulness=0.330
═══════════════════════════════════════════════════════
```

### JSON Report

Machine-readable format saved with `--output`. Contains everything: global metrics, slice breakdowns, per-question results with retrieval traces, judge reasoning, and claims. Suitable for CI diffing and comparison across runs.

```bash
# Compare two runs (built-in, see Closing the Feedback Loop below)
uv run python -m idp_azure.evaluation compare baseline.json experiment.json
```

---

## Closing the Feedback Loop

The eval framework doesn't just measure — it helps you **optimize**. Three tools close the loop from "here's how the system performs" to "here's what to change and did it work":

```
Eval → Report → Compare → Diagnose → Sweep → Pick best → Re-eval
         │                    ↑                              │
         └────────── regression gate (CI) ◄──────────────────┘
```

### 1. Report Comparator — Did my change help?

Compare two evaluation runs side-by-side to see exactly what improved and what regressed:

```bash
# Run baseline eval
uv run python -m idp_azure.evaluation run \
  --dataset data/eval/dataset.jsonl --output baseline.json

# ... make changes (chunking, prompts, top_k, etc.) ...

# Run experiment eval
uv run python -m idp_azure.evaluation run \
  --dataset data/eval/dataset.jsonl --output experiment.json

# Compare
uv run python -m idp_azure.evaluation compare baseline.json experiment.json
```

Output:
```
═══════════════════════════════════════════════════════
Report Comparison
═══════════════════════════════════════════════════════
Baseline:   a1b2c3d4
Experiment: e5f6g7h8

── Global Metrics ─────────────────────────────────────
Metric                Baseline  Experiment  Delta    Change
precision@10          0.700     0.750       +0.050   +7.1%  ▲
recall@10             0.850     0.820       -0.030   -3.5%  ▼
ndcg@10               0.780     0.810       +0.030   +3.8%  ▲
mrr                   0.900     0.900       +0.000    0.0%  ─
faithfulness          0.750     0.800       +0.050   +6.7%  ▲

── Slice: table ───────────────────────────────────────
precision@10          0.500     0.600       +0.100   +20.0% ▲

── Summary ────────────────────────────────────────────
Improvements: 4    Regressions: 1    Unchanged: 1
═══════════════════════════════════════════════════════
```

Programmatic usage:

```python
from idp_azure.evaluation.compare import load_report, compare_reports

baseline = load_report("baseline.json")
experiment = load_report("experiment.json")
result = compare_reports(baseline, experiment)

for delta in result.regressions:
    print(f"⚠ {delta.metric}: {delta.baseline:.3f} → {delta.experiment:.3f} ({delta.pct_change:+.1f}%)")
```

### 2. Parameter Sweep — Find the best configuration

Automatically test multiple retrieval configurations and rank them by a target metric:

```bash
# Sweep top_k and search_mode, rank by ndcg@10
uv run python -m idp_azure.evaluation sweep \
  --dataset data/eval/dataset.jsonl \
  --top-k 5,10,15,20 \
  --search-mode hybrid,knowledge_base \
  --target ndcg@10
```

Output:
```
═══════════════════════════════════════════════════════
Parameter Sweep Results
═══════════════════════════════════════════════════════
Target metric: ndcg@10
Configurations tested: 8

Rank  top_k  search_mode      ndcg@10  precision@10  recall@10
1     10     hybrid           0.810    0.750         0.850
2     15     hybrid           0.800    0.720         0.890
3     20     hybrid           0.790    0.700         0.920
4     5      hybrid           0.720    0.800         0.700
5     10     knowledge_base   0.710    0.680         0.820
...
═══════════════════════════════════════════════════════
```

By default, sweeps skip LLM judges and answer correctness (expensive). Add `--with-judges` if you need them.

Programmatic usage:

```python
from idp_azure.evaluation.sweep import SweepConfig, run_sweep

config = SweepConfig(
    dataset_path="data/eval/dataset.jsonl",
    param_grid={"top_k": [5, 10, 15, 20], "search_mode": ["hybrid"]},
    target_metric="ndcg@10",
)
results = run_sweep(config)
best = results[0]
print(f"Best config: {best.params} → {best.target_score:.3f}")
```

### 3. Regression Gate — CI quality gate

Check that metrics meet minimum thresholds. Returns exit code 1 on failure — use in CI pipelines to block PRs that degrade quality:

```bash
# Check thresholds (exit code 1 on failure)
uv run python -m idp_azure.evaluation check report.json \
  --threshold ndcg@10=0.7 \
  --threshold faithfulness=0.8 \
  --threshold hit@10=0.9
```

Output:
```
── Regression Gate ────────────────────────────────────
✓ ndcg@10          0.780 ≥ 0.700
✓ hit@10           1.000 ≥ 0.900
✗ faithfulness     0.650 < 0.800  (shortfall: -0.150)

⚠ recall@10        0.770 ≥ 0.700  (within 10% of threshold)

RESULT: FAIL (1 threshold not met)
───────────────────────────────────────────────────────
```

CI integration example (GitHub Actions):

```yaml
- name: Run evaluation
  run: |
    uv run python -m idp_azure.evaluation run \
      --dataset data/eval/dataset.jsonl \
      --output report.json

- name: Quality gate
  run: |
    uv run python -m idp_azure.evaluation check report.json \
      --threshold ndcg@10=0.7 \
      --threshold faithfulness=0.8 \
      --threshold hit@10=0.9
```

Programmatic usage:

```python
from idp_azure.evaluation.compare import check_thresholds, load_report

report = load_report("report.json")
result = check_thresholds(report, {"ndcg@10": 0.7, "faithfulness": 0.8})

if not result.passed:
    for f in result.failures:
        print(f"FAIL: {f['metric']} = {f['actual']:.3f} < {f['threshold']:.3f}")
    sys.exit(1)
```

---

## Optimization Workflow — Putting It All Together

A complete optimization cycle:

```bash
# 1. Establish baseline
uv run python -m idp_azure.evaluation run \
  --dataset data/eval/dataset.jsonl --output baseline.json

# 2. Read the report — identify weak slices (e.g., "table" NDCG is 0.3)

# 3. Sweep for optimal retrieval params
uv run python -m idp_azure.evaluation sweep \
  --dataset data/eval/dataset.jsonl \
  --top-k 5,10,15,20 --target ndcg@10

# 4. Apply best config, make code changes (chunking, prompts, etc.)

# 5. Run experiment eval
uv run python -m idp_azure.evaluation run \
  --dataset data/eval/dataset.jsonl --output experiment.json

# 6. Compare: did it work?
uv run python -m idp_azure.evaluation compare baseline.json experiment.json

# 7. Gate: does it meet quality bar?
uv run python -m idp_azure.evaluation check experiment.json \
  --threshold ndcg@10=0.7 --threshold faithfulness=0.8
```

### Metric → Root Cause → Optimization Lever

| Metric Failure | What It Tells You | Lever to Pull |
|---|---|---|
| Low Recall@K | Missing relevant chunks | Smaller chunk size, more overlap, increase `top_k` |
| Low Precision@K | Too much noise in results | Decrease `top_k`, add reranker score threshold |
| Low NDCG@10 | Right chunks found, wrong ranking | Tune hybrid weights (BM25 vs vector), add dedicated reranker |
| Low Faithfulness | Hallucination | Strengthen system prompt grounding, lower temperature |
| Low Relevance | Off-topic answers | Fix retrieval upstream, refine system prompt |
| Low Completeness | Partial answers | Increase `top_k` for more context, improve chunking coherence |
| Low Answer Correctness | Factually wrong answers | Check if retrieval is returning wrong chunks |
| Low Citation Accuracy | Wrong sources cited | Fix reference propagation in retrieval pipeline |

**Slice breakdowns are key** — global averages hide problems. If `table` questions have NDCG 0.3 while `simple-qa` is at 0.9, you know exactly where to invest.

---

## Architecture

```
src/idp_azure/evaluation/
├── __init__.py
├── __main__.py              # CLI: run, compare, check, sweep subcommands
├── models.py                # EvalQuestion, RetrievalTrace, JudgeResult, EvalResult, EvalReport
├── dataset.py               # JSONL loader + validation
├── runner.py                # Orchestrates: dataset → retrieval → metrics → judges → report
├── compare.py               # Report comparator + regression gate (thresholds)
├── sweep.py                 # Parameter sweep runner
├── metrics/
│   ├── __init__.py
│   ├── retrieval.py          # Precision@K, Recall@K, NDCG@K, MRR, Hit@K, AP (pure math)
│   └── answer.py             # LLM-as-Judge (faithfulness, relevance, completeness),
│                             # answer correctness (embeddings), abstention, citations
└── reporters/
    ├── __init__.py
    ├── json_reporter.py      # Machine-readable JSON output
    └── console_reporter.py   # Human-readable terminal output
```

### Design Decisions

See [docs/adr-eval-framework.md](../../docs/adr-eval-framework.md) for the full Architecture Decision Record, including why we chose custom code over DSPy and Azure AI Evaluation SDK.

Key choices:
- **Binary/ternary labels** over 1–5 Likert scales — less inter-rater noise, clearer decision boundaries
- **Claim-level faithfulness** following the RAGAS pattern — more actionable than a single binary label
- **Chain-of-thought reasoning** in every judge output — G-Eval pattern improves judge quality and provides audit trail
- **`gpt-4o-mini` as default judge** — avoids self-preference bias when the generator uses `gpt-4o`
- **Traditional IR metrics** (not RAGAS context precision) — deterministic, free, reproducible
- **Zero new dependencies** — IR metrics are pure Python math, judges use existing `openai` client
