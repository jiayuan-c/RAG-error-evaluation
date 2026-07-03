import streamlit as st
from index_io import Query, load_chunks, load_doc_embeddings
from encoder import encode
from retriever_dense import DenseRetriever
from generator_ds import generate

@st.cache_resource
def load_system():
    chunks = load_chunks()
    dense = DenseRetriever(load_doc_embeddings())
    retrievers = {"dense": dense}

    # Optional retrievers — picked up automatically once the files exist.
    try:
        from retriever_bm25 import BM25Retriever
        retrievers["bm25"] = BM25Retriever(chunks)
    except ImportError:
        pass
    try:
        from retriever_hybrid import HybridRetriever
        if "bm25" in retrievers:
            retrievers["hybrid"] = HybridRetriever(dense, retrievers["bm25"])
    except ImportError:
        pass

    return chunks, retrievers

st.title("Modulhandbuch Q&A")
st.caption("Masters Programme Computer Science INF-M-120 — retrieval-augmented Q&A (Gemini)")

chunks, retrievers = load_system()
method = st.selectbox("Retrieval method", list(retrievers.keys()))
question = st.text_input("Your question")
k = st.slider("Number of results", 1, 10, 5)

if st.button("Ask") and question:
    with st.spinner("Retrieving..."):
        q = Query(text=question, vec=encode([question])[0])
        results = retrievers[method].search(q, k=k)
    contexts = [f"[{chunks[i]['code']}] {chunks[i]['name']}\n{chunks[i]['text']}"
                for i, _ in results]

    # Answer (graceful: if the LLM/key is unavailable, fall back to sources only)
    with st.spinner("Generating answer..."):
        try:
            answer = generate(question, contexts)
            st.subheader("Answer")
            st.write(answer)
        except Exception as e:
            st.warning(f"LLM unavailable — showing retrieved sources only.\n\n{e}")

    # References (always shown)
    st.subheader("References")
    for i, score in results:
        c = chunks[i]
        st.markdown(f"**{c['code']} — {c['name']}**  ·  score `{score:.3f}`")
        with st.expander("Show chunk text"):
            st.text(c["text"])
