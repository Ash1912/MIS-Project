# MIS-Project: Private AI Assistants using Local LLM and RAG

A set of **8 private AI assistants** that run completely on a laptop. They answer questions from company or institution documents using **RAG (Retrieval Augmented Generation)**, without sending any data to ChatGPT, Gemini or any public cloud.

> **Course:** MIS (PGDM, FOSTIIMA), Semester 3
> **Assignment:** Design and implement a private AI assistant using a local LLM and a company knowledge base.

---

## Table of Contents

1. [Project Objective](#1-project-objective)
2. [Why Private AI?](#2-why-private-ai)
3. [Training vs Retrieval](#3-training-vs-retrieval)
4. [Architecture](#4-architecture)
5. [Tech Stack](#5-tech-stack)
6. [The 8 Use Cases](#6-the-8-use-cases)
7. [Repository Structure](#7-repository-structure)
8. [Prerequisites](#8-prerequisites)
9. [Setup and Run (any use case)](#9-setup-and-run-any-use-case)
10. [Script Reference](#10-script-reference)
11. [Testing and Results](#11-testing-and-results)
12. [Improvements and Lessons Learned](#12-improvements-and-lessons-learned)
13. [Troubleshooting](#13-troubleshooting)
14. [Limitations](#14-limitations)
15. [Notes on the Sample Documents](#15-notes-on-the-sample-documents)

---

## 1. Project Objective

Build an internal AI assistant that answers employee, customer or student questions from a private knowledge base of PDF documents, while keeping all data on the local machine.

**Learning objectives**

- Private AI deployment (data privacy)
- Local LLM execution
- Vector databases
- RAG (Retrieval Augmented Generation)
- Business use cases of GenAI
- Difference between training and retrieval

---

## 2. Why Private AI?

Management does not want policy documents, contracts, salary bands, patient or customer information uploaded to public AI services.

| Concern | How this project handles it |
|---|---|
| Data leaving the company | PDFs, vector database and LLM all stay on the laptop |
| Cloud dependency | No API keys and no cloud calls when answering questions |
| Cost | No per-query charges |
| Control | Documents can be updated or removed at any time |

> Internet is needed only once to download the Ollama model and the embedding model. After that, the assistants work offline.

---

## 3. Training vs Retrieval

| | Training / Fine-tuning | Retrieval (RAG) |
|---|---|---|
| What changes | The model's internal weights | Nothing in the model |
| Cost and time | High | Low |
| Updating information | Retrain the model | Replace the PDF and re-run `ingest.py` |
| Company data exposure | Data is baked into the model | Data stays in a separate local database |

**Without RAG**, the model has never seen the company's documents, so it cannot answer company-specific questions. For example, asked *"What is the leave policy of ABC Ltd?"*, `llama3.2` replied that it has no information about the company.

**With RAG**, the relevant document text is retrieved and given to the model together with the question.

---

## 4. Architecture

```
PDF Documents
      |
      v
Text Extraction (PyPDFLoader)
      |
      v
Chunking (RecursiveCharacterTextSplitter, 1000 chars / 200 overlap)
      |
      v
Embeddings (all-MiniLM-L6-v2, runs locally)
      |
      v
Vector Database (ChromaDB)
      |
      v
Similarity Search (top-k chunks)
      |
      v
Relevant Context + Question  -->  Prompt
      |
      v
Ollama LLM (llama3.2)
      |
      v
Answer
```

| Stage | Purpose |
|---|---|
| Text extraction | Reads text out of the PDFs |
| Chunking | Splits text into small pieces so only relevant parts are retrieved |
| Embeddings | Converts each chunk into numbers that capture its meaning |
| ChromaDB | Stores the vectors locally on disk |
| Similarity search | Finds the chunks closest in meaning to the question |
| Ollama LLM | Reads the question and context, then writes the answer |

---

## 5. Tech Stack

| Component | Tool |
|---|---|
| Local LLM runtime | [Ollama](https://ollama.com) |
| Model | `llama3.2` (optionally `mistral`) |
| Orchestration | LangChain |
| PDF loading | PyPDF |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB |
| Language | Python 3.10+ |

---

## 6. The 8 Use Cases

Each use case has its own folder with 5 sample PDFs, its own scripts and its own vector database.

| # | Use Case | Fictional Organisation | Documents in KnowledgeBase | Sample Questions |
|---|---|---|---|---|
| 1 | **HR Policy Assistant** | ABC Company Ltd | HR Policy, Leave Policy, Employee Handbook, Code of Conduct, Training Policy | Casual leaves per year? Maternity leave? Notice period? Travel reimbursement? Per-diem? Mandatory training hours? |
| 2 | **Recruitment Assistant** | TechNova Solutions Ltd | Recruitment Policy, Job Descriptions, Interview Process Guide, Salary and Benefits, Onboarding and Joining Process | Interview rounds? Offer letter time? Referral bonus? Probation period? |
| 3 | **Finance Policy Assistant** | Meridian Industries Ltd | Expense Reimbursement, Travel and Per-Diem, Procurement and Purchase, Budget and Approval Authority, Payroll and Invoice Payment | Claim deadline? Domestic per-diem? Quotations needed? Who approves above 25 lakh? |
| 4 | **University Admission Assistant** | XYZ University | Admission Policy and Eligibility, Application Process and Dates, Fee Structure and Scholarships, Hostel and Campus Facilities, Refund and Cancellation | UG eligibility? Last date to apply? MBA fee? Hostel fee? Refund policy? |
| 5 | **Hospital FAQ Assistant** | CarePlus Hospital | OPD and Appointment Guide, Departments and Doctors, Admission and Billing, Insurance and Cashless, Visitor and Emergency | OPD timings? Specialist fee? Cashless available? Visiting hours? |
| 6 | **Insurance Claim Assistant** | SafeGuard Insurance Ltd | Claim Filing Process, Documents Required, Coverage and Exclusions, Claim Settlement Timeline, Claim Rejection and Grievance | Intimation deadline? Documents for health claim? Is cosmetic surgery covered? Settlement time? |
| 7 | **Legal Contract Assistant** | Apex Technologies Pvt Ltd | Service Agreement, Non-Disclosure Agreement, Employment Contract, Vendor Supply Agreement, Termination and Dispute Resolution | Notice period? Liability cap? Confidentiality duration? Non-compete? Late delivery penalty? |
| 8 | **Customer Support Assistant** | QuickMart Online Pvt Ltd | Return and Refund, Shipping and Delivery, Order Cancellation and Payment FAQ, Warranty and Technical Support, Support Contact and Escalation | Return period? Refund time? Free shipping? Cancel after shipping? COD limit? Warranty? |

### Domain guardrails

Sensitive domains include rules in the prompt so the assistant stays within its role:

| Use Case | Guardrail |
|---|---|
| 5. Hospital | No medical advice or diagnosis; tells the person to consult a doctor |
| 6. Insurance | Never promises a claim will be approved; final decisions rest with the claims team |
| 7. Legal | Explains what the contract says; does not give legal advice |
| 8. Customer Support | Never shares personal or payment information; never promises refunds |

---

## 7. Repository Structure

```
MIS-Project/
|
|-- README.md
|-- .gitignore
|
|-- PrivateAI/                              (Use Case 1: HR Policy Assistant)
|   |-- KnowledgeBase/                      (5 PDFs)
|   |-- ingest.py
|   |-- ask.py
|   |-- result_table.py
|   `-- results_table.csv
|
|-- UseCase_2_RecruitmentAssistant/
|   `-- PrivateAI/
|       |-- KnowledgeBase/
|       |-- ingest.py
|       |-- ask.py
|       |-- result_table.py
|       `-- results_table.csv
|
|-- UseCase_3_FinancePolicyAssistant/
|   `-- PrivateAI/  ...same layout...
|
|-- UseCase_4_ UniversityAdmissionAssistant/
|   `-- PrivateAI/  ...same layout...
|
|-- UseCase_5_HospitalFAQAssistant/
|   `-- PrivateAI/  ...same layout...
|
|-- UseCase_6_InsuranceClaimAssistant/
|   `-- PrivateAI/  ...same layout...
|
|-- UseCase_7_LegalContractAssistant/
|   `-- PrivateAI/  ...same layout...
|
`-- UseCase_8_CustomerSupportAssistant/
    `-- PrivateAI/  ...same layout...
```

> **Folder names:** adjust the tree above to match your actual folders. The Use Case 4 folder name contains a space (`UseCase_4_ UniversityAdmissionAssistant`), so always put its path in quotes in commands. Renaming it to `UseCase_4_UniversityAdmissionAssistant` avoids this.

**Generated folders (do not commit):** `venv/` and `db/` are created on the machine and should not be pushed to Git.

---

## 8. Prerequisites

- Windows, macOS or Linux laptop with **8 GB RAM minimum** (16 GB recommended)
- About **5 GB** free disk space
- **Python 3.10 or higher** (tick "Add Python to PATH" when installing)
- **Ollama** installed from https://ollama.com

Install Ollama, then pull the model once:

```bash
ollama --version
ollama pull llama3.2
ollama list
```

Quick test of the model on its own:

```bash
ollama run llama3.2
>>> What is HR Analytics?
>>> /bye
```

---

## 9. Setup and Run (any use case)

Each use case has its own virtual environment and database. Replace the folder path with the use case you want.

**Step 1. Open the use case folder**

```bash
M:
cd "M:\PGDM_FOSTIIMA\PostGraduation\3 semester\MIS\MIS-Project\UseCase_8_CustomerSupportAssistant\PrivateAI"
```

**Step 2. Create and activate a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
```

**Step 3. Install dependencies**

```bash
pip install langchain langchain-community langchain-text-splitters langchain-huggingface langchain-chroma langchain-ollama chromadb sentence-transformers pypdf ollama
```

**Step 4. Add the PDFs** into the `KnowledgeBase/` folder.

**Step 5. Build the vector database**

```bash
python ingest.py
```

**Step 6. Ask the test questions**

```bash
python ask.py
```

**Step 7. Generate the results table**

```bash
python result_table.py
```

Open `results_table.csv` in Excel and fill the last column, *Correct? (Yes/No)*, by comparing each answer with the source PDF.

> **Important:** every time a PDF is added or edited, run `python ingest.py` again.

---

## 10. Script Reference

| Script | What it does |
|---|---|
| `ingest.py` | Deletes the old `db/`, loads every PDF, merges pages, splits into chunks (1000 chars, 200 overlap), adds the document name to each chunk, creates local embeddings and stores them in ChromaDB |
| `ask.py` | Loads the database, retrieves the top matching chunks for each test question, builds a prompt and asks `llama3.2` (temperature 0). Prints the answer and its source PDF |
| `result_table.py` | Reuses `ask.py` to run all test questions and saves question, answer and source into `results_table.csv` |
| `debug.py` (optional) | Prints the retrieved chunks and similarity scores for one question, to find out whether retrieval or the model caused a wrong answer |

**Key settings**

| Setting | Value | Reason |
|---|---|---|
| `chunk_size` | 1000 | Keeps related facts (for example, a full document list) in one chunk |
| `chunk_overlap` | 200 | Avoids cutting facts at chunk boundaries |
| `k` (chunks retrieved) | 4 | Enough context without too much noise |
| `temperature` | 0 | Consistent answers and less guessing |
| Embedding model | `all-MiniLM-L6-v2` | Small, fast and runs locally |

---

## 11. Testing and Results

Each use case was tested with business questions in categories such as policy, process, fees, coverage and escalation. For every use case:

1. The model was first asked a company-specific question **without RAG** to show that it cannot know private documents.
2. The same kind of questions were then asked **with RAG**.
3. Each answer was compared with the source PDF and marked Correct or Incorrect in `results_table.csv`.

| # | Use Case | Results file | Accuracy (fill in) |
|---|---|---|---|
| 1 | HR Policy Assistant | `PrivateAI/results_table.csv` | _/_ |
| 2 | Recruitment Assistant | `UseCase_2_RecruitmentAssistant/PrivateAI/results_table.csv` | _/_ |
| 3 | Finance Policy Assistant | `UseCase_3_FinancePolicyAssistant/PrivateAI/results_table.csv` | _/_ |
| 4 | University Admission Assistant | `UseCase_4_ UniversityAdmissionAssistant/PrivateAI/results_table.csv` | _/_ |
| 5 | Hospital FAQ Assistant | `UseCase_5_HospitalFAQAssistant/PrivateAI/results_table.csv` | _/_ |
| 6 | Insurance Claim Assistant | `UseCase_6_InsuranceClaimAssistant/PrivateAI/results_table.csv` | _/_ |
| 7 | Legal Contract Assistant | `UseCase_7_LegalContractAssistant/PrivateAI/results_table.csv` | _/_ |
| 8 | Customer Support Assistant | `UseCase_8_CustomerSupportAssistant/PrivateAI/results_table.csv` | _/_ |

> Fill the *Accuracy* column from your own checked results tables.

---

## 12. Improvements and Lessons Learned

While testing, some answers were wrong even though the information was in the PDFs (seen clearly in Use Case 6 and Use Case 8). The causes and fixes were:

| Problem | Cause | Fix |
|---|---|---|
| Outdated or duplicate answers after editing a PDF | `Chroma.from_documents` **adds** to the existing database on every run | `ingest.py` now deletes `db/` before rebuilding |
| Lists (such as required documents) were incomplete | 500-character chunks split the list | Chunk size 1000, overlap 200, and pages merged before splitting |
| Model mixed up similar sections (health vs motor claims) | Chunks had no document context | The document name is added inside every chunk |
| Inconsistent answers | Default temperature allowed random variation | `temperature=0` |
| Many "Not found" answers to yes/no questions | Prompt was too strict, so the small model refused when a small inference was needed | Prompt rewritten: answer Yes/No with the condition, and use "Not found" only when no related information exists |
| Model said "as stated in Rule 1" | Numbered prompt rules leaked into the answer | Rules written as bullets with "Do not mention these guidelines" |
| Invented details (portals, ticket IDs) | Small model filled gaps | Prompt says to add no detail that is not in the context |
| Yes/No questions on negative cases failed | Documents stated only the positive case | Documents now also state the negative case in words (for example, "COD is not available above ₹10,000") |

**Main lessons**

- RAG quality depends on **chunking, retrieval, prompt design, document wording and model size**, not just on having the documents.
- Printing the retrieved chunks (`debug.py`) quickly shows whether the problem is retrieval or the model.
- A larger local model such as `mistral` follows instructions better than `llama3.2`, at the cost of speed and memory.
- Guardrails in the prompt are important in sensitive domains such as health, insurance, legal and customer data.

---

## 13. Troubleshooting

| Problem | Solution |
|---|---|
| `ollama` is not recognised | Close and reopen the terminal, or restart the laptop |
| Connection error when running `ask.py` | Ollama is not running. Open the Ollama app or run `ollama serve` |
| `ModuleNotFoundError` | Virtual environment is not active. Run `venv\Scripts\activate` |
| No PDFs found / 0 chunks | Run scripts from inside the `PrivateAI` folder and check the PDFs are in `KnowledgeBase/` |
| PDF shows 0 characters | PDF is image-based. Re-export from Word using Save As PDF |
| `db` cannot be deleted | Another terminal is using it. Close other Python windows and try again |
| Path error with Use Case 4 | Put the full path in quotes because of the space in the folder name |
| Slow answers | Normal on a laptop without a GPU. Close other programs or try `llama3.2:1b` |
| Wrong answers | Run `debug.py`, reword unclear sentences in the PDF, re-run `ingest.py`, or try `mistral` |
| HuggingFace "unauthenticated requests" warning | Harmless. Only affects download speed |

---

## 14. Limitations

- A small local model (3B parameters) can still make mistakes with numbers, long lists and similar clauses across documents.
- Answers are only as accurate as the documents. Unclear or missing wording leads to unclear answers.
- Scanned (image-only) PDFs need OCR, which is not included.
- The assistants explain policy only. They do not approve claims, refunds or hiring decisions, and do not replace a doctor, lawyer or human support agent.
- Important details such as fees, amounts and legal terms should always be verified against the source document.

---

## 15. Notes on the Sample Documents

All organisations (ABC Company Ltd, TechNova Solutions Ltd, Meridian Industries Ltd, XYZ University, CarePlus Hospital, SafeGuard Insurance Ltd, Apex Technologies Pvt Ltd and QuickMart Online Pvt Ltd) and all numbers in the documents are **fictional and created for academic use only**. They do not represent any real company, institution, policy, contract or legal advice.

---

## Suggested `.gitignore`

```
venv/
db/
__pycache__/
*.pyc
```