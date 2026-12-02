import csv
import html
import sys
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

sys.stdout.reconfigure(encoding="utf-8")  # avoids Rs/₹ symbol errors on Windows

# ---------------- SETTINGS ----------------
K = 3   # number of chunks retrieved. If an answer is wrong, change to 4 and re-run.
# ------------------------------------------

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=embeddings)
llm = OllamaLLM(model="llama3.2")

# (Category, Question, keywords that MUST appear in a correct answer)
# EDIT the keywords to match the numbers written in YOUR PDFs.
tests = [
    ("HR",       "How many casual leaves are allowed?",      ["12"]),
    ("HR",       "What is maternity leave policy?",          ["26"]),
    ("HR",       "What is notice period?",                   ["60"]),
    ("Finance",  "What is travel reimbursement policy?",     ["reimburs"]),
    ("Finance",  "What is per-diem allowance?",              ["per-diem"]),
    ("Training", "How many training hours are mandatory?",   ["40"]),
]


def ask(query):
    results = db.similarity_search(query, k=K)
    context = "\n".join([r.page_content for r in results])

    # Which PDF and page the context came from (useful for the report)
    sources = []
    for r in results:
        name = Path(r.metadata.get("source", "unknown")).name
        page = r.metadata.get("page", 0) + 1
        label = f"{name} (p.{page})"
        if label not in sources:
            sources.append(label)

    prompt = f"""
Answer using company policy only. If the answer is not in the context,
say "Not found in company documents."

Context:
{context}

Question:
{query}
"""
    answer = llm.invoke(prompt)
    return answer.strip(), sources


rows = []
for category, question, keywords in tests:
    print("\nQ:", question)
    answer, sources = ask(question)
    print("A:", answer)

    clean = " ".join(answer.split())  # remove line breaks for the table
    matched = all(k.lower() in clean.lower() for k in keywords)
    verdict = "Yes" if matched else "No - check manually"

    rows.append({
        "Category": category,
        "Question": question,
        "Answer from assistant": clean,
        "Source document": "; ".join(sources),
        "Matches document?": verdict,
        "k used": K,
    })

# ---------- Save as CSV (opens in Excel) ----------
headers = list(rows[0].keys())
with open("results_table.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=headers)
    writer.writeheader()
    writer.writerows(rows)

# ---------- Save as HTML (open in browser, copy-paste into Word) ----------
table = "<table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse;font-family:Arial;font-size:12px'>"
table += "<tr style='background:#d9e2f3'>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"
for row in rows:
    table += "<tr>" + "".join(f"<td>{html.escape(str(row[h]))}</td>" for h in headers) + "</tr>"
table += "</table>"
with open("results_table.html", "w", encoding="utf-8") as f:
    f.write("<html><head><meta charset='utf-8'></head><body>"
            "<h3>Business Testing Results - HR Policy Assistant</h3>"
            + table + "</body></html>")

print("\n\nDone. Files created in this folder:")
print("  results_table.csv   (open in Excel)")
print("  results_table.html  (open in browser, copy table into Word)")