"""
RAGAS evaluation for the Clinical RAG QA pipeline.

Reuses the exact same retrieval + generation chain as app.py, so the
scores reflect what your Streamlit app actually returns to users.

Verified against your installed versions:
  ragas==0.3.0, langchain==0.3.27, langchain-community==0.3.29,
  langchain-qdrant==0.2.0, langchain-groq==0.3.8

Run:
    python evaluate.py
"""

import os
import pandas as pd
from dotenv import load_dotenv

from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_groq import ChatGroq

from ragas import evaluate, EvaluationDataset
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

load_dotenv()

# ---------------------------------------------------------------------
# 1. EDIT THIS: your evaluation set (question + ground-truth answer)
#    RAGAS needs a "reference" answer for context_recall / context_precision.
#    Write these yourself from your clinical handbooks so they're a fair
#    ground truth — don't let an LLM generate them for you.
#
#    Aim for 20-50+ questions, and don't only use "easy" questions that
#    closely match your source text. Include:
#      - direct lookup questions (like the ones below)
#      - multi-hop questions that need info from more than one chunk
#      - paraphrased/indirect phrasings of the same underlying question
#      - out-of-corpus questions with NO answer in your documents, to
#        check the system correctly says "I don't know" instead of
#        hallucinating (score these by whether it refused, not by
#        recall/precision)
# ---------------------------------------------------------------------
EVAL_SET = [
    # --- Existing Questions ---
    {
        "question": "What is the standard treatment for stage 1 seminoma?",
        "ground_truth": "Single dose carboplatin AUC 7. Check counts every week for 2 weeks post chemotherapy.",
    },
    {
        "question": "What is metastatic disease?",
        "ground_truth": "Metastatic disease (Stage IV) refers to disseminated malignant disease that has spread from the primary site. In solid tumors, it is usually incurable, and management aims to prolong survival and improve quality of life using systemic treatments like chemotherapy, immunotherapy, or palliative care alone.",
    },

    # --- New Questions from the Medical Oncology Handbook ---
    {
        "question": "What is the clinical definition of febrile neutropenia?",
        "ground_truth": "A single oral temperature of 38.3 C or a temperature >= 38 C on two occasions over 1 hour, coupled with an absolute neutrophil count (ANC) <= 500/microL or <= 1000/microL with a predicted rapid decline to less than 500/microL.",
    },
    {
        "question": "What premedications are recommended to prevent allergic reactions before administering Paclitaxel?",
        "ground_truth": "Dexamethasone 20 mg oral (12 hours and 6 hours before therapy), Promethazine 25 mg IV (30-60 minutes before), and Ranitidine 50 mg IV (30-60 minutes before).",
    },
    {
        "question": "How is the dose for Carboplatin calculated?",
        "ground_truth": "Carboplatin dose is adjusted based on renal function using the formula: Dose = AUC x (GFR + 25).",
    },
    {
        "question": "What action should be taken if a patient on checkpoint inhibitor immunotherapy experiences a grade 3 or 4 immune-mediated toxicity?",
        "ground_truth": "Treatment with the checkpoint inhibitor should be permanently discontinued, and high doses of corticosteroids (prednisone 1 to 2 mg/kg/day or equivalent) should be administered.",
    },
    {
        "question": "If a patient with febrile neutropenia has a persistent fever on day 5 of broad-spectrum antibiotics, what is the next step in management?",
        "ground_truth": "Antifungal therapy should be added, such as Amphotericin B (0.5-1.5 mg/kg/day) or Fluconazole (400mg/day).",
    },
    {
        "question": "Which targeted therapies are indicated for patients with Non-Small Cell Lung Cancer (NSCLC) harboring an EGFR mutation?",
        "ground_truth": "EGFR inhibitors such as Afatinib (which is preferred), Erlotinib, or Gefitinib.",
    },
    {
        "question": "What are the high-risk features for Gastro-Intestinal Stromal Tumours (GIST) that necessitate adjuvant Imatinib therapy?",
        "ground_truth": "Primary GIST greater than 5 cm with a mitotic count of >5/50 high power fields (HPF); primary GIST greater than 10 cm with any mitotic rate; or a primary GIST with a mitotic count of >10/50 HPF.",
    },
    {
        "question": "What are the prognostic factors used to determine risk in early breast cancer?",
        "ground_truth": "Tumor size, age of the patient, tumor grade, axillary node status, receptor status (ER/PR/Her2), and the presence of lympho-vascular invasion (LVI).",
    },
    {
        "question": "Which class of antiemetic drug is Aprepitant (Emend)?",
        "ground_truth": "Aprepitant is a Neurokinin 1 (NK1) receptor antagonist, used for the prophylaxis of chemotherapy-induced emesis.",
    },

    # --- New Questions from 'Cancer and Cure: A Critical Analysis' ---
    {
        "question": "At what size or cell count does cancer generally become detectable as a mass?",
        "ground_truth": "In general, cancer must reach a size of 1 cm, or be comprised of 1 million cells, before it is detected as a mass.",
    },
    {
        "question": "According to Roy and Saikia, what are the four events that can cause cancer cells to stop growing?",
        "ground_truth": "1) The cancerous mass is removed surgically; (2) using chemotherapy or another cancer-specific medication like hormonal therapy; (3) using radiation therapy; or (4) the cancer cells shrink and disappear on their own.",
    },
    {
        "question": "What is the 5-year survival rate for breast cancer if it is detected while still in localized form, compared to Stage IV?",
        "ground_truth": "Patients whose breast cancer is detected while still localized have a 5-year survival rate of 98%, which drops to just 22% by Stage IV.",
    },

    # --- Out-of-Corpus / Anti-Hallucination Question ---
    {
        "question": "What is the recommended surgical technique and immunosuppressive protocol for a pediatric heart transplant?",
        "ground_truth": "I don't know.",
        # Note: If your LLM tries to answer this using outside knowledge, RAGAs will lower your 'Faithfulness' score,
        # because a good RAG system should strictly say "I don't know" when the answer isn't in the provided PDFs.
    }
]

_PLACEHOLDER = "REPLACE_WITH_YOUR_REFERENCE_ANSWER"

# ---------------------------------------------------------------------
# RunConfig for the RAGAS judge calls.
#
# Groq's free/developer tier has fairly tight requests-per-minute limits.
# RAGAS's default (max_workers=16, timeout=180) fires up to 16 concurrent
# judge calls per metric batch — that's easy to burst past Groq's rate
# limit, so requests queue/throttle and RAGAS's per-job clock runs out
# before a response ever comes back. That shows up as
# "Exception raised in Job[n]: TimeoutError()" even though nothing is
# actually broken — it's a concurrency/rate-limit mismatch, not a real
# hang. Lowering max_workers and raising timeout/retries fixes this for
# most Groq accounts. If you still see timeouts with these settings,
# your account's RPM limit is likely lower still — try max_workers=1.
# ---------------------------------------------------------------------
RAGAS_RUN_CONFIG = RunConfig(
    # seconds per job (default 180) — more headroom for slower judge models
    timeout=300,
    max_retries=5,    # retry transient failures instead of giving up
    max_wait=90,      # cap on backoff between retries
    max_workers=2,    # low concurrency to stay under Groq's rate limit
)


def build_chain():
    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        temperature=0.1,
        max_tokens=1024,
    )

    embeddings = SentenceTransformerEmbeddings(
        model_name="NeuML/pubmedbert-base-embeddings"
    )

    client = QdrantClient(path="./local_qdrant_db")
    db = QdrantVectorStore(
        client=client, embedding=embeddings, collection_name="vector_db"
    )
    retriever = db.as_retriever(search_kwargs={"k": 3})

    system_prompt = (
        "Use the following pieces of information to answer the user's question. "
        "If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\n"
        "Context: {context}"
    )
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{input}")]
    )

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    qa_chain = create_retrieval_chain(retriever, question_answer_chain)

    return qa_chain, llm, embeddings


def run_pipeline(qa_chain):
    """Run every eval question through the live RAG chain and collect
    (question, answer, retrieved_contexts, ground_truth) rows."""
    rows = []
    for item in EVAL_SET:
        question = item["question"]
        print(f"→ Running: {question}")
        result = qa_chain.invoke({"input": question})

        answer = result["answer"]
        contexts = [doc.page_content for doc in result.get("context", [])]

        rows.append(
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": item["ground_truth"],
            }
        )
    return rows


def main():
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit(
            "GROQ_API_KEY not found in environment (.env). Set it before running.")

    unfilled = [item["question"]
                for item in EVAL_SET if item["ground_truth"] == _PLACEHOLDER]
    if unfilled:
        raise SystemExit(
            "EVAL_SET has unfilled ground_truth placeholders for:\n  - "
            + "\n  - ".join(unfilled)
            + "\n\ncontext_recall and context_precision compare against these reference "
            "answers, so leaving them as placeholders produces meaningless scores. "
            "Write real reference answers from your source documents before running."
        )
    if len(EVAL_SET) < 10:
        print(
            f"⚠ Warning: only {len(EVAL_SET)} questions in EVAL_SET. RAGAS scores on this few "
            "samples are noisy and not meaningful for a report — aim for 20-50+ before "
            "publishing results.\n"
        )

    qa_chain, llm, embeddings = build_chain()

    print("=" * 60)
    print("Running RAG pipeline over evaluation set...")
    print("=" * 60)
    rows = run_pipeline(qa_chain)

    dataset = EvaluationDataset.from_list(rows)

    # Judge LLM: by default this reuses the same Groq model that generated
    # the answers. That's convenient but has two downsides worth knowing
    # about before you publish results:
    #   1. Self-evaluation bias — a model judging its own outputs tends to
    #      be more lenient than an independent judge.
    #   2. Llama-3.3-70B via Groq isn't always reliable at strict JSON
    #      output, which is what caused the OutputParserException you saw.
    # Set JUDGE_MODEL to a different Groq model (or swap in ChatOpenAI /
    # another provider) if you want a more independent, more JSON-reliable
    # judge for your published numbers.
    judge_model_name = os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile")
    judge_llm = (
        llm if judge_model_name == "llama-3.3-70b-versatile"
        else ChatGroq(model_name=judge_model_name, temperature=0.0, max_tokens=1024)
    )
    ragas_llm = LangchainLLMWrapper(judge_llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

    metrics = [Faithfulness(), AnswerRelevancy(),
               ContextPrecision(), ContextRecall()]

    print("=" * 60)
    print("Running RAGAS evaluation...")
    print("=" * 60)
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=RAGAS_RUN_CONFIG,
        raise_exceptions=False,  # keep False so one bad row doesn't kill the whole run;
                                 # flip to True temporarily if you need to see the real
                                 # underlying error instead of a silent NaN
    )

    df = result.to_pandas()
    out_path = "ragas_eval_results.csv"
    df.to_csv(out_path, index=False)

    score_cols = [c for c in df.columns if c in
                  ("faithfulness", "answer_relevancy", "context_precision", "context_recall")]

    print("=" * 60)
    print("RAGAS Results")
    print("=" * 60)
    print(f"{'metric':<20}{'mean':<10}{'valid N':<10}{'total N'}")
    any_dropped = False
    for col in score_cols:
        valid = df[col].notna().sum()
        total = len(df)
        mean_score = df[col].mean(skipna=True)
        if valid < total:
            any_dropped = True
        print(f"{col:<20}{mean_score:<10.3f}{valid:<10}{total}")

    if any_dropped:
        print(
            "\n⚠ Warning: some metrics have fewer valid scores than total rows — the judge "
            "LLM failed to produce a parseable verdict for those rows (see NaN in the CSV), "
            "and the mean above silently excludes them. Do not report these means as-is; "
            "either re-run, use raise_exceptions=True to fail loudly, or clearly disclose the "
            "dropped count in your report."
        )

    print(f"\n✓ Per-question scores saved to {out_path}")
    print(df)


if __name__ == "__main__":
    main()
