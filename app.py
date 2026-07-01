import os
import streamlit as st
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_groq import ChatGroq

# Load environment variables (GROQ_API_KEY)
load_dotenv()

# Page Configuration
st.set_page_config(page_title="Clinical RAG QA", page_icon="🧬", layout="wide")

# Sidebar for architecture messaging
with st.sidebar:
    st.header("Pipeline Architecture")
    st.markdown("""
    This Enterprise Clinical QA System demonstrates a production-ready Retrieval-Augmented Generation pipeline.
    
    * **LLM Engine:** Llama-3 (70B) via Groq API
    * **Embeddings:** PubMedBERT
    * **Vector Store:** Qdrant (Local Storage)
    * **Evaluation:** RAGAs Framework
    """)
    st.divider()
    st.caption(
        "Designed for low-latency, high-accuracy medical literature retrieval.")

st.title("🧬 Medical Literature QA System")
st.markdown("Ask complex medical and oncological queries. The system will retrieve relevant context from clinical handbooks and synthesize a precise answer.")

# Initialize heavy components once and cache them


@st.cache_resource(show_spinner=False)
def init_qa_chain():
    # Initialize Groq
    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        temperature=0.1,
        max_tokens=1024
    )

    # Initialize Embeddings
    embeddings = SentenceTransformerEmbeddings(
        model_name="NeuML/pubmedbert-base-embeddings")

    # Connect to Qdrant (Reading from the local path) using new integration
    client = QdrantClient(path="./local_qdrant_db")
    db = QdrantVectorStore(
        client=client, embedding=embeddings, collection_name="vector_db")
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # Modern Prompt Setup
    system_prompt = (
        "Use the following pieces of information to answer the user's question. "
        "If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\n"
        "Context: {context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # Build the Modern LCEL Chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    qa_chain = create_retrieval_chain(retriever, question_answer_chain)

    return qa_chain


# Load the pipeline
with st.spinner("Initializing Vector Database and LLM..."):
    rag_chain = init_qa_chain()

# UI Chat Input
query = st.chat_input(
    "Enter your medical query here (e.g., 'What is the standard treatment for stage 1 seminoma?')")

if query:
    # Display user query
    st.chat_message("user").markdown(query)

    # Process and display response
    with st.chat_message("assistant"):
        with st.spinner("Searching literature and generating answer..."):
            # The modern chain uses .invoke() instead of calling the chain directly
            response = rag_chain.invoke({"input": query})
            answer = response['answer']
            source_documents = response.get('context', [])

            # Display the generated answer
            st.markdown(answer)

            # Display the context chunks in expanders
            st.divider()
            st.subheader("📚 Retrieved Context")
            if source_documents:
                for i, doc in enumerate(source_documents):
                    # Clean up the file path for display
                    doc_name = os.path.basename(
                        doc.metadata.get('source', 'Unknown Document'))
                    with st.expander(f"Source {i+1}: {doc_name}"):
                        st.write(doc.page_content)
            else:
                st.info("No context retrieved for this query.")
