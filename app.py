import streamlit as st
from faiss_rag import answer_query

st.title("IITB CampusBot — FAISS RAG Version")

query = st.text_input("Ask your question:")

if st.button("Search"):
    answer, ctx = answer_query(query)
    st.subheader("Answer")
    st.write(answer)

    st.subheader("Context")
    for doc, meta, dist in ctx:
        st.write(f"Source: {meta['title']} (dist={dist})")
        st.write(doc)
        st.write("---")
