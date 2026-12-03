from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=embeddings)
llm = OllamaLLM(model="llama3.2")

tests = [
    ("Termination", "What is the termination notice period in the service agreement?"),
    ("Liability", "What is the limit of liability of the service provider?"),
    ("Confidentiality", "How long does the confidentiality obligation last?"),
    ("Employment", "What is the non-compete period?"),
    ("Vendor", "What is the penalty for late delivery?"),
    ("Disputes", "How are disputes resolved and which law governs?"),
    ("Breach", "How many days are given to cure a material breach?"),
]

def ask(query):
    results = db.similarity_search(query, k=3)
    context = "\n".join(r.page_content for r in results)
    prompt = f"""
You are a Legal Contract Assistant for Apex Technologies Pvt Ltd.
Answer using the contract documents only. Quote the numbers and periods
exactly as written. If the answer is not in the context, say
"Not found in contract documents."
Do not give legal advice. Only explain what the contract says and suggest
consulting a qualified lawyer for legal decisions.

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