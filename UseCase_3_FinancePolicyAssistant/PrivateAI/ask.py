from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=embeddings)
llm = OllamaLLM(model="llama3.2")

tests = [
    ("Reimbursement", "What is the deadline for submitting expense claims?"),
    ("Travel", "What is the per-diem allowance for domestic travel?"),
    ("Travel", "What is the hotel limit per night?"),
    ("Procurement", "How many quotations are needed for a purchase of 50,000 rupees?"),
    ("Approval", "Who approves expenses above 25 lakh?"),
    ("Payment", "Within how many days are vendor invoices paid?"),
    ("Payroll", "When is salary credited?"),
]

def ask(query):
    results = db.similarity_search(query, k=3)
    context = "\n".join(r.page_content for r in results)
    prompt = f"""
You are a Finance Policy Assistant for Meridian Industries Ltd.
Answer using the company finance policy documents only. If the answer is
not in the context, say "Not found in company documents."

Context:
{context}

Question:
{query}
"""
    answer = llm.invoke(prompt).strip()
    sources = sorted(set(Path(r.metadata.get("source", "")).name for r in results))
    return answer, ", ".join(sources)

if __name__ == "__main__":
    for category, q in tests:
        print("\nQ:", q)
        answer, source = ask(q)
        print("A:", answer)
        print("Source:", source)