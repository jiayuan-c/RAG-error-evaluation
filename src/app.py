import streamlit as st
import requests

WEBHOOK_URL = "http://localhost:5678/webhook-test/RAG-query"

st.title("Modulhandbuch Q&A")
st.caption("Masters Programme Computer Science INF-M-120")

question = st.text_input("Your question")

if st.button("Ask") and question:
    with st.spinner("Thinking..."):
        resp = requests.post(WEBHOOK_URL, json={"question": question})
        resp.raise_for_status()
        st.write(resp.text)
