import os
import pandas as pd

from dotenv import load_dotenv
from datasets import Dataset

from qdrant_client import QdrantClient

from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_groq import ChatGroq

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

# -----------------------------------------------------
# Load Environment Variables
# -----------------------------------------------------

load_dotenv()

# -----------------------------------------------------
# Initialize LLM
# -----------------------------------------------------

llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0.0,
    max_tokens=1024,
)

# -----------------------------------------------------
# Initialize Embeddings
# -----------------------------------------------------

embeddings = SentenceTransformerEmbeddings(
    model_name="NeuML/pubmedbert-base-embeddings"
)

# -----------------------------------------------------
# Load Local Qdrant Database
# -----------------------------------------------------

client = QdrantClient(path="./local_qdrant_db")

vector_store = QdrantVectorStore(
    client=client,
    embedding=embeddings,
    collection_name="vector_db",
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

# -----------------------------------------------------
# Prompt
# -----------------------------------------------------

system_prompt = (
    "Use the following pieces of information to answer the user's question. "
    "If the answer is not present in the context, say you don't know.\n\n"
    "Context:\n{context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(
    llm,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    question_answer_chain
)

# -----------------------------------------------------
# Evaluation Dataset
# -----------------------------------------------------

questions = [
    "What are the six essential alterations in cell physiology in malignancy?",
    "What is the standard treatment for stage 1 seminoma?",
    "What is TNM staging?",
    "What is chemotherapy?",
    "What is radiotherapy?",
]

ground_truths = [
    [
        "Self-sufficiency in growth signals, evasion of apoptosis, insensitivity to anti-growth signals, sustained angiogenesis, tissue invasion and metastasis, and limitless replicative potential."
    ],
    [
        "Single dose Carboplatin AUC 7 followed by surveillance."
    ],
    [
        "TNM staging classifies cancers according to Tumor, Node and Metastasis."
    ],
    [
        "Chemotherapy is the use of anti-cancer drugs to destroy cancer cells."
    ],
    [
        "Radiotherapy uses ionizing radiation to destroy cancer cells."
    ],
]

# -----------------------------------------------------
# Generate Answers
# -----------------------------------------------------

answers = []
contexts = []

print("=" * 60)
print("Generating answers...")
print("=" * 60)

for question in questions:

    result = rag_chain.invoke(
        {
            "input": question
        }
    )

    answers.append(result["answer"])

    contexts.append(
        [
            doc.page_content
            for doc in result["context"]
        ]
    )

print("Finished generating answers.")

# -----------------------------------------------------
# Build Dataset
# -----------------------------------------------------

dataset = Dataset.from_dict(
    {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }
)

# -----------------------------------------------------
# Evaluate
# -----------------------------------------------------

print("=" * 60)
print("Running RAGAS Evaluation...")
print("=" * 60)

results = evaluate(
    dataset=dataset,
    llm=llm,
    embeddings=embeddings,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ],
)

# -----------------------------------------------------
# Print Results
# -----------------------------------------------------

print("\nEvaluation Results\n")
print(results)

# -----------------------------------------------------
# Save Results
# -----------------------------------------------------

df = pd.DataFrame(
    {
        "Question": questions,
        "Answer": answers,
        "Ground Truth": [gt[0] for gt in ground_truths],
    }
)

df.to_csv(
    "evaluation_results.csv",
    index=False,
)

print("\nSaved evaluation_results.csv")
