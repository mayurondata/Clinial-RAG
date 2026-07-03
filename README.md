# Enterprise Clinical QA System (Medical RAG)

A production-inspired Retrieval-Augmented Generation (RAG) application for answering complex medical and oncology-related questions using clinical literature.

This system combines **PubMedBERT biomedical embeddings**, a local **Qdrant** vector database, **LangChain LCEL**, and **Groq's Llama-3.3-70B-Versatile** model to retrieve relevant medical context and generate grounded, low-latency responses through an interactive Streamlit interface.

The project also includes an automated **RAGAS evaluation pipeline** for measuring retrieval quality and response grounding using industry-standard RAG evaluation metrics.

---

# Overview

The project is designed to support literature-grounded question answering over medical PDF documents. It combines semantic retrieval with large language model inference to generate context-aware medical responses and includes a RAGAS-based evaluation framework to objectively assess retrieval quality and answer faithfulness.

---

# Features

- Retrieval-Augmented Generation (RAG) pipeline
- Semantic search over medical PDF documents
- Biomedical embeddings using PubMedBERT
- Low-latency inference using the Groq API
- Local Qdrant vector database (no external database dependency)
- LangChain LCEL retrieval pipeline
- Interactive Streamlit web application
- Source document inspection for answer transparency
- Modular PDF ingestion pipeline
- Automated RAGAS evaluation framework
- Evaluation of retrieval and generation quality
- Easily extensible medical knowledge base

---

# System Architecture

```text
Medical PDF Documents
        │
        ▼
DirectoryLoader (LangChain)
        │
        ▼
RecursiveCharacterTextSplitter
        │
        ▼
PubMedBERT Embedding Generation
        │
        ▼
Local Qdrant Vector Database
        │
        ▼
Semantic Similarity Search
        │
        ▼
Top-K Relevant Chunks
        │
        ▼
Groq Llama-3.3-70B-Versatile
        │
        ▼
Grounded Medical Response
        │
        ▼
Streamlit User Interface
```

---

# Tech Stack

| Component              | Technology                     |
| ---------------------- | ------------------------------ |
| Programming Language   | Python                         |
| Frontend               | Streamlit                      |
| LLM                    | Groq (Llama-3.3-70B-Versatile) |
| Framework              | LangChain (LCEL)               |
| Embedding Model        | NeuML PubMedBERT               |
| Vector Database        | Local Qdrant                   |
| Document Loader        | PyPDFLoader                    |
| Text Chunking          | RecursiveCharacterTextSplitter |
| Evaluation             | RAGAS                          |
| Environment Management | python-dotenv                  |

---

# Project Structure

```text
MedicalRAG/
│
├── app.py                  # Streamlit application
├── ingest.py               # PDF ingestion and vector database creation
├── evaluate.py             # RAGAS evaluation pipeline
├── requirements.txt
├── README.md
├── .gitignore
├── .env                    # Stores GROQ_API_KEY (not committed)
│
├── Data/                   # Medical PDF documents
├── local_qdrant_db/        # Generated local vector database
└── screenshots/            # Application screenshots
```

> **Note:** `local_qdrant_db/` is automatically generated after running `ingest.py` and should not be committed to GitHub.

---

# Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/MedicalRAG.git
cd MedicalRAG
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv medrag
medrag\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv medrag
source medrag/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Configure Environment Variables

Create a `.env` file inside the project root.

```text
GROQ_API_KEY=your_groq_api_key_here
```

---

## 5. Add Medical Literature

Place your PDF documents inside the `Data/` directory.

Example:

```text
Data/
├── oncology_handbook.pdf
├── breast_cancer.pdf
├── chemotherapy.pdf
```

---

## 6. Build the Vector Database

Run the ingestion pipeline.

```bash
python ingest.py
```

This step will:

- Load PDF documents
- Split them into semantic chunks
- Generate PubMedBERT embeddings
- Build a local Qdrant vector database

---

## 7. Launch the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## 8. Evaluate the RAG Pipeline

Run the automated evaluation pipeline.

```bash
python evaluate.py
```

The evaluation uses the same retrieval and generation pipeline as the Streamlit application and computes RAGAS metrics to assess retrieval quality and response grounding.

---

# Example Queries

Try questions such as:

- What is the standard treatment for Stage I seminoma?
- Explain the TNM staging system.
- What are BRCA mutations?
- What are the side effects of chemotherapy?
- What are the hallmarks of cancer?
- What is adjuvant therapy?
- Explain the role of radiotherapy in oncology.

---

# How It Works

1. The user submits a medical question through the Streamlit interface.
2. The query is converted into a biomedical embedding using PubMedBERT.
3. Qdrant retrieves the most semantically relevant document chunks.
4. Retrieved context is combined with the user's question.
5. Groq's Llama-3.3-70B model generates a grounded answer using the retrieved literature.
6. The application displays both the generated response and supporting source documents.
7. The evaluation pipeline measures retrieval and answer quality using RAGAS.

---

# Current Capabilities

- Medical literature retrieval
- Context-aware answer generation
- Biomedical semantic search
- Source document transparency
- Local Qdrant vector database
- Modular PDF ingestion pipeline
- Low-latency inference using Groq
- Automated RAGAS evaluation
- Retrieval quality assessment
- Answer grounding evaluation

---

# Evaluation

The project includes an automated evaluation pipeline built using **RAGAS (Retrieval-Augmented Generation Assessment)**.

The evaluation framework measures:

- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall

## Sample Evaluation Results

| Metric            |     Score |
| ----------------- | --------: |
| Faithfulness      | **0.933** |
| Answer Relevancy  | **0.794** |
| Context Precision | **0.756** |
| Context Recall    | **0.917** |

> **Note:** Evaluation was performed on a curated benchmark of medical question-answer pairs. Some metrics were computed on a subset of valid samples due to occasional LLM-based evaluation failures, which are a known limitation of automated evaluation pipelines.

The evaluation pipeline reuses the exact retrieval and generation workflow employed by the Streamlit application, ensuring that reported metrics closely reflect real application behavior.

---

# Future Improvements

- Hybrid RAG with general LLM fallback
- Cross-encoder reranking
- Hybrid dense + sparse retrieval
- Query rewriting
- Multi-document citation support
- Docker deployment
- Cloud-hosted Qdrant
- Medical knowledge graph integration
- Conversational memory
- Interactive evaluation dashboard
- Larger benchmark datasets for comprehensive RAG evaluation

---

## 📸 Application Preview

The project features an interactive Streamlit web application that enables users to ask medical questions in natural language, retrieve the most relevant clinical literature using semantic search, and generate grounded responses powered by a Retrieval-Augmented Generation (RAG) pipeline.

<p align="center">
  <img src="artifacts/MedicalRAG.png" alt="Enterprise Clinical QA System" width="900"/>
</p>

---

# Contributing

Contributions, suggestions, and improvements are welcome.

Feel free to open an issue or submit a pull request for bug fixes, enhancements, or new features.

---

# License

This project is released under the **MIT License**.

---

# Author

**Mayuresh Joshi**

M.Tech in Data Science

### Areas of Interest

- Artificial Intelligence
- Retrieval-Augmented Generation (RAG)
- Large Language Models (LLMs)
- Machine Learning
- Natural Language Processing
- Data Science
