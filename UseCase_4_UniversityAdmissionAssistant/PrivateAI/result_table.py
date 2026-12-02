import csv
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=embeddings)
llm = OllamaLLM(model="llama3.2")

tests = [
    ("Eligibility", "What is the eligibility criteria for UG admission?"),
    ("Dates", "What is the last date to apply?"),
    ("Documents", "What documents are required for admission?"),
    ("Fees", "What is the fee for MBA?"),
    ("Scholarships", "What scholarships are available?"),
    ("Hostel", "What is the hostel fee?"),
    ("Refund", "What is the refund policy?"),
]

def ask(query):
    results = db.similarity_search(query, k=3)
    context = "\n".join(r.page_content for r in results)
    prompt = f"""
You are a University Admission Assistant.
Answer using the university documents only. If the answer is not in the
context, say "Not found in university documents."

Context:
{context}

Question:
{query}
"""
    answer = llm.invoke(prompt).strip()
    sources = sorted(set(Path(r.metadata.get("source", "")).name for r in results))
    return answer, ", ".join(sources)

rows = []
for category, question in tests:
    print("Asking:", question)
    answer, source = ask(question)
    rows.append([category, question, answer, source, ""])  # last column: fill Yes/No yourself

with open("results_table.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["Category", "Question", "Answer from assistant", "Source PDF", "Correct? (Yes/No)"])
    writer.writerows(rows)

print("\nDone. Saved to results_table.csv")