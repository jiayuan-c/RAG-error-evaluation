# Project logic — where the RAG fails and how we fix it

## 1. System and benchmarks
- RAG: dense / BM25 / hybrid retrieval + DeepSeek generation (cited answers)
- **benchmark1**: 120 realistic questions → locates *where* errors happen
- **benchmark2**: 574 controlled queries (41 modules × 4 name types × bare/sentence) → explains *why*

## 2. Diagnosis (Step 2, benchmark1)
- Error distribution depends on the retriever:
    - BM25: retrieval-dominated (30.8% retrieval vs 10.8% generation)
    - dense / hybrid: roughly even (~15% / 15%)
- Pooled, retrieval is the largest single error source
- → two treatment tracks: **A. reduce retrieval errors**, **B. reduce generation errors**

## A. Reducing retrieval errors
### A1. Reranking (done, Jiayuan)
- Effect differs by retriever, **not** a uniform gain:
    - BM25: retrieval errors 30.8% → 18.3% (OK 58.3% → 70.0%)
    - dense: 15.0% → 15.8%, no gain; hybrid: 13.3% → 16.7%, slightly worse
- Conclusion: reranking fixes bad *ordering*, not queries that carry no signal
- Remaining retrieval errors → A2

### A2. Identifier problem (done, Steps 3–5)
- Motivation: manual inspection of error cases + literature that shows dense struggles on short entity-like queries
- **Step 3, phrasing**: full names robust (97.6 → 97.1, built-in control); acronyms weak and worse in sentences (73.2 → 63.4); damage concentrated in few modules (worst: INF-MSE rank 1 → 20)
- **Step 4, retriever comparison**: hypothesis "BM25/hybrid will handle codes" not supported — position codes: BM25 R@5=0.12, dense R@1=0.61, hybrid 0.20 → nobody reliable; exception: official codes, hybrid perfect. Cause: typed code shares no token with the text (WP3 vs "WP 3") and has no meaning
- **Step 5, alias lookup**: 164 normalized keys, no collisions; position codes 0.20 → **1.00**, bare acronyms 0.41 → **1.00**; sentence queries 0/410 fired (dilution stays open), realistic questions 0/120 fired (no regression)

## B. Reducing generation errors (OPEN — decide today)
- Human evaluation in progress (post-rerank error cases)
- So far: generation errors concentrate on counting/aggregation questions
- Candidate: swap the generator model — undecided
- Risk: report due Jul 13; a model swap unfreezes all Step 2 numbers
- Proposal: report diagnosis + direction, leave the experiment as future work