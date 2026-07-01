import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
)
from langchain_qdrant import QdrantVectorStore


print("=" * 60)
print("Initializing Medical RAG Ingestion Pipeline...")
print("=" * 60)

# -----------------------------
# Initialize Embedding Model
# -----------------------------
embeddings = SentenceTransformerEmbeddings(
    model_name="NeuML/pubmedbert-base-embeddings"
)

print("✓ Embedding model loaded.")

# -----------------------------
# Load PDF Documents
# -----------------------------
loader = DirectoryLoader(
    "Data",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    show_progress=True,
)

documents = loader.load()

print(f"✓ Loaded {len(documents)} PDF pages.")

# -----------------------------
# Split Documents
# -----------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
)

texts = text_splitter.split_documents(documents)

print(f"✓ Created {len(texts)} text chunks.")

# -----------------------------
# Create Local Qdrant Database
# -----------------------------
QdrantVectorStore.from_documents(
    documents=texts,
    embedding=embeddings,
    path="./local_qdrant_db",
    collection_name="vector_db",
)

print("✓ Local Qdrant database created successfully.")
print("✓ Collection Name : vector_db")
print("✓ Database Path   : ./local_qdrant_db")
print("=" * 60)
print("Medical RAG ingestion completed successfully!")
print("=" * 60)
