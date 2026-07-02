# Enterprise Clinical QA System (Medical RAG)

A production-inspired Retrieval-Augmented Generation (RAG) application for answering complex medical and oncology-related questions using clinical literature.

This system combines PubMedBERT embeddings, a local Qdrant vector database, LangChain, and Groq's Llama 3.3-70B model to retrieve relevant medical context and generate grounded, low-latency responses through an interactive Streamlit interface.

---

## Overview

The project is designed to support literature-grounded question answering over medical PDF documents. It uses semantic retrieval to identify the most relevant context and passes that context to a large language model for response generation.

---

## Features

- Retrieval-Augmented Generation (RAG) pipeline.
- Semantic search over medical PDF documents.
- Biomedical embeddings using PubMedBERT.
- Low-latency inference using the Groq API.
- Local Qdrant vector database with no external database dependency.
- LangChain LCEL-based retrieval pipeline.
- Interactive Streamlit web application.
- Source document inspection for answer transparency.
- Modular ingestion pipeline for expanding the knowledge base.
- Scalable design for additional medical literature.

---

## System Architecture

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

## Tech Stack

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
| Environment Management | python-dotenv                  |

---

## Project Structure

```text
MedicalRAG/
│
├── app.py                  # Streamlit application
├── ingest.py               # PDF ingestion and vector database creation
├── evaluate.py             # Evaluation pipeline (under development)
├── requirements.txt
├── README.md
├── .gitignore
├── .env                    # Stores GROQ_API_KEY (not committed)
│
├── Data/                   # Medical PDF documents
├── local_qdrant_db/        # Generated local vector database
└── screenshots/            # Application screenshots (optional)
```

> Note: `local_qdrant_db/` is generated after running `ingest.py` and should not be committed to GitHub.

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/MedicalRAG.git
cd MedicalRAG
```

### 2. Create a Virtual Environment

#### Windows

```bash
python -m venv medrag
medrag\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv medrag
source medrag/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```text
GROQ_API_KEY=your_groq_api_key_here
```

### 5. Add Medical Literature

Place your PDF documents inside the `Data/` directory.

Example:

```text
Data/
├── oncology_handbook.pdf
├── breast_cancer.pdf
├── chemotherapy.pdf
```

### 6. Build the Vector Database

Run the ingestion pipeline:

```bash
python ingest.py
```

This step will:

- Load all PDF documents.
- Split them into semantic chunks.
- Generate PubMedBERT embeddings.
- Create a local Qdrant vector database.

### 7. Launch the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## Example Queries

You can test the system with questions such as:

- What is the standard treatment for Stage 1 seminoma?
- Explain the TNM staging system.
- What are BRCA mutations?
- What are the side effects of chemotherapy?
- What are the hallmarks of cancer?
- What is adjuvant therapy?
- Explain the role of radiotherapy in oncology.

---

## How It Works

1. The user submits a medical query through the Streamlit interface.
2. The query is converted into a biomedical embedding using PubMedBERT.
3. Qdrant performs semantic similarity search to retrieve the most relevant document chunks.
4. The retrieved context is combined with the user's question.
5. Groq's Llama-3.3-70B model generates a grounded response using the retrieved medical literature.
6. The application displays both the generated answer and the supporting source documents for transparency.

---

## Current Capabilities

- Medical literature retrieval.
- Context-aware answer generation.
- Source document inspection.
- Local vector database support.
- Modular ingestion pipeline.
- Low-latency inference using Groq.

---

## Evaluation

An automated evaluation pipeline is currently under development.

Planned evaluation areas include:

- Retrieval quality assessment.
- Semantic similarity scoring.
- Response latency analysis.
- Answer correctness benchmarking.
- RAGAS-based evaluation metrics.
- Hallucination detection.

---

## Future Improvements

- Hybrid RAG and general LLM fallback.
- Cross-encoder reranking.
- Query rewriting.
- Multi-document citation support.
- Docker deployment.
- Cloud-hosted Qdrant.
- Medical knowledge graph integration.
- Conversational memory.
- Advanced evaluation dashboard.

---

---

## 📸 Application Preview

The project features an interactive Streamlit web application that enables users to ask medical questions in natural language, retrieve the most relevant clinical literature using semantic search, and generate grounded responses powered by a Retrieval-Augmented Generation (RAG) pipeline.

<p align="center">
  <img src="artifacts/MedicalRAG.png" alt="Enterprise Clinical QA System" width="900"/>
</p>

---

## Contributing

Contributions, suggestions, and improvements are welcome. Please open an issue to discuss major changes, or submit a pull request for enhancements and fixes.

---

## License

This project is released under the MIT License.

---

## Author

**Mayuresh Joshi**

M.Tech in Data Science

Areas of interest:

- Artificial Intelligence
- Retrieval-Augmented Generation
- Large Language Models
- Machine Learning
- Natural Language Processing
- Data Science
