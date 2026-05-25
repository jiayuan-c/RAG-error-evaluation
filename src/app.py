import streamlit as st
import requests

WEBHOOK_URL = "http://localhost:5678/webhook-test/RAG-query"

st.title("Modulhandbuch Q&A")
st.caption("Masters Programme Computer Science INF-M-120")

question = st.text_input("Your question")

if st.button("Ask") and question:
    with st.spinner("Thinking..."):
        resp = requests.post(WEBHOOK_URL, json={"query": question})  # use "query" to match n8n field
        resp.raise_for_status()
        data = resp.json()  # parse JSON response

        st.write(data["answer"])  # display answer only

        # display sources
        if "sources" in data:
            st.subheader("Sources")
            for s in data["sources"]:
                st.write(f"- **{s['code']}** {s['name']} (score: {s['score']:.2f})")