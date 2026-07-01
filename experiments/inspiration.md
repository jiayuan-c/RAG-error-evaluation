# inspiration

I made a small test:

- "Is MSE available in the winter?" → dense top-5 all wrong → correct module is ranked 15
- INF-MSE with 4 phrases:
    - MSE→1,
    - Methods of Software Engineering→1,
    - MSE winter→19,
    - Is MSE available in winter?→15

The retriever isn't failing on the course; it's failing on the phrasing — everyday words like 'available' and 'winter' dominate the embedding and drown out the one term that matters."

- query INF-MSE → dense rank 10, BM25 rank 2

RQ1: Do failures concentrate in retrieval or generation?

RQ2: How does query surface form / phrasing affect retrieval? Does it hold across embedding models?

H1 semantic dilution: When a discriminative identifier ( an acronym) is embedded in a natural-language question, high-frequency context words dominate the embedding and dilute the identifier's signal, lowering the goal module's rank

RQ3: Which retrieval strategy handles identifier/ phrasing queries - dense/ BM25/ hybrid/ alias index - and is there a class no standard method solves?

H2: Dense retrieval cannot exploit **literal identifier strings with no distributional semantics**, wheras BM25 can.

H3: Acronyms present in the text are recoverable by lexical matching; positional codes not present as a contiguous token (WP2 vs "WP 2") are recoverable by neither dense nor BM25 → need an explicit alias index (normalization)

RQ4: Does Leung's failure taxonomy fit this domain, or does it need a new "structural- identifier retrieval failure" class?