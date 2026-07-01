# experiments

> First confirm **where** it fails (retrieval) → then **why** it fails (phrasing) → then **who can fix it** (lexical vs. semantic) → then **actually fix** it (alias index) → then show **it's not a fluke** (other models / catalogues).

## Step 1: build 2 structured benchmarks

1. build the structured benchmark based on Gold_0_2.txt

    ```json
    {
      "question": "How many credits does IT Security provide?",
      "gold_module": "INF-ITS",
      "gold_answer": "6 ECTs",
      "type": "lookup",
      "answerable": true
    }
    ```

    - then ask two persons to cross-check gold_answer

2. build an additional structured benchmark **with controlled query-form variants**
    - Purpose: cleanly prove what causes the failure
    - Controlled set:
        - for each module, store 4 identifiers.

            ```json
            {
              "gold": "INF-MSE",
              "name": "Methods of Software Engineering",
              "identifiers": {
                "full_name": "Methods of Software Engineering",
                "acronym": "MSE",
                "official_code": "INF-MSE",
                "position_code": "WP3"   // without space!
              }
            }
            ```

        - Then write a script to generate the queries with the carriers.json ( already uploaded, a few sentence templates with {X})
            - For INF-MSE:
                - "MSE"   & "When is MSE taught?" (one per carrier)
                - "Methods of Software Engineering"  & "When is Methods of Software Engineering taught?"
                - "INF-MSE"
                - "WP3"
            - output example

                ```json
                {
                  "gold": "INF-MSE",
                  "identifier": "full_name",
                  "context": "bare",
                  "text": "Methods of Software Engineering"
                }

                {
                  "gold": "INF-MSE",
                  "identifier": "full_name",
                  "context": "sentence",
                  "carrier": "c1",
                  "text": "What are the requirements for Methods of Software Engineering?"
                }
                ```

- After this benchmark is completed, let 2 people cross-check every gold

## Step 2: Baseline failure diagnosis: run the whole RAG pipeline **with benchmark1** and **locate** the failing stage

- Aim: Prove with data that the bottleneck is retrieval, not generation
- **simplified Leung's analysis pipeline, since our data is well-structured ( a module is a chunk naturally, so we skip chunking errors and we don't have rerank part):**
    1. Retrieve top-5 → Is the gold module in top-5?
    2. Build context from top-5, feed the top-5 to the generator →  get the answer
    3. Judge correctness ( human check) vs gold answer
    4. Label by fixed tree:
        1. gold not in top-5 → retrieval error;
            - not being retrieved at all also belongs to retrieval error
        2. gold in top-5 but answer wrong → generation error;
        3. correct → ok
    5. compute percentage
- **output: a failure-distribution table (retrieval% & generation% & OK%) proving retrieval dominates**

## Step 3: Controlled query-form experiment: why retrieval fails

- Hold the information need fixed, vary only the surface form, across N modules; measure rank / Recall@k / MRR per form;

1. for each module run dense retrieval on the four forms; record where the correct module ranks
    → an 41*4 table
2. average: in_sentence_rank = mean rank across the carriers
3. compute the dilution penalty per module, separately for each identifier:
    1. penalty = in_sentence_rank - bare_rank
4. compare penalty (acronym) vs penalty ( full_name) **across all modules** with a paired Wilcoxon test → p-value

    ```python
    from scipy.stats import wilcoxon

    acronym_penalties  = [...]
    fullname_penalties = [...]

    stat, p = wilcoxon(acronym_penalties, fullname_penalties)
    print("p =", p)


    #1. small p (e.g. < 0.05): the two penalties differ significantly
    # Then read medians to get the direction:
    # acronym_median > fullname_median
    -> H1 semantic dilution
    #2. large p → "could just be random noise"
    -> embedding dilutes not only acronym but also full name
    ```

5. report the effect size:
    1. median penalty for each type
    2. report percentage of modules where the acronym got worse

**Output: a 41*4 table with boxplot, penalty, p-value, effect size**

## Step 4: Retriever experiment:

- the second benchmark; three retrievers (dense, BM25, hybrid)

1. for each module, run its bare official code + bare position code through dense / BM25 / hybrid, record where the correct module ranks under each.

    **→ a table: each code × three retrievers.**

2. dense vs BM25 on official codes:
    1. based on the table pair rank_dense and rank_bm25 per module and run a paired Wilcoxon.

        → H2 (we confirm it also happens in our domain)

3. position codes: report each retriever's percentage of modules with gold outside top-5.

    → position codes defeat dense, BM25, and hybrid → there's a query class nobody handles (H3)

    It's also what we need to recover in step5

4. Diagnostic: Do these  codes actually appear as a findable word in the module's text?

    keyword search (BM25) can only find a module if the exact typed word is written in that module's text.  For example:

    - WP3 → the student types "WP3", but the text writes it "WP 3" (with a space) → to a keyword search those are two different things, so it doesn't match. And "WP" appears in every elective module, so it can't pick out the right one → no method finds it ❌

    This explains the H2 vs H3 split: official codes contain a rare word that's actually in the text (BM25 wins), but position codes don't match the text and aren't distinctive (nobody wins).

## Step 5: For the query that no method handles: how to recover?

- also use the second becnhmark
1. Build the alias table ( for lookup): for every module, read its three identifiers from modules.json and map each one to the module:

    ```python
    "WP 3"     → INF-MSE
    "INF-MSE"  → INF-MSE
    "MSE"      → INF-MSE

    #Store each key in a normalized form:
        #lowercase, spaces and hyphens removed —
        #"WP 3", "WP3", "wp3"  →  all normalize to "wp3"  →  INF-MSE
    ```

2. wrap the retriever ("alias-aware retriever"). When a query comes in:
    1. Normalize the query the same way (lowercase, strip spaces/hyphens).
    2. If the normalized query matches an alias entry → return that module at rank 1.
    3. If it doesn't match → fall back to normal retrieval (dense or hybrid).
3. re-run the same frozen benchmark with this alias-aware retriever — identical queries, only the method changed.
4. compare before vs after (plain retriever → alias-aware):
    - Recall@1 and MRR per code type.
    - Per-query rank improvement = rank_before − rank_after; paired Wilcoxon → is the improvement significant?
    - Recovery rate:  percentage of code queries that now land at rank 1
    - What may be not fixed: dilution cases are not exact codes, so the alias never fires

## Step 6: optional for robustness

- Repeat Steps 3–4 with 2–3 embedding models; map the observed failures onto Leung's taxonomy and propose a new "structural-identifier retrieval failure" class.
