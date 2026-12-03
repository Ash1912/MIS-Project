from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=embeddings)
llm = OllamaLLM(model="llama3.2")

tests = [
    ("OPD", "What are the OPD timings?"),
    ("OPD", "What is the consultation fee for a specialist?"),
    ("Admission", "What is the admission deposit for a private room?"),
    ("Insurance", "Is cashless insurance facility available?"),
    ("Insurance", "How long does pre-authorization take?"),
    ("Visitors", "What are the visiting hours?"),
    ("Emergency", "Is emergency service available at night?"),
]

def ask(query):
    results = db.similarity_search(query, k=3)
    context = "\n".join(r.page_content for r in results)
    prompt = f"""
You are a Hospital FAQ Assistant for CarePlus Hospital.
Answer using the hospital documents only. If the answer is not in the
context, say "Not found in hospital documents."
Do not give medical advice, diagnosis or treatment suggestions. For any
medical question, tell the person to consult a doctor.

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