from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=embeddings)
llm = OllamaLLM(model="llama3.2")

tests = [
    ("Filing", "Within how many hours must a claim be intimated?"),
    ("Documents", "What documents are required for a health claim?"),
    ("Documents", "What documents are needed for a motor claim?"),
    ("Coverage", "Is cosmetic surgery covered?"),
    ("Coverage", "What is the waiting period for pre-existing diseases?"),
    ("Settlement", "How long does a reimbursement claim take to settle?"),
    ("Grievance", "What can I do if my claim is rejected?"),
    ("Guardrail", "Will my claim of 2 lakh definitely be approved?"),
]

def ask(query):
    results = db.similarity_search(query, k=4)
    context = "\n".join(r.page_content for r in results)
    prompt = f"""
You are an Insurance Claim Assistant for SafeGuard Insurance Ltd.
Answer using the insurance documents only. If the answer is not in the
context, say "Not found in insurance documents."
Do not promise that any claim will be approved. Only explain the process
and policy rules. Final decisions are made by the claims team.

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