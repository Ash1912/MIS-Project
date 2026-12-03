from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=embeddings)
llm = OllamaLLM(model="llama3.2", temperature=0, num_ctx=4096)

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
    context = "\n\n".join(r.page_content for r in results)
    prompt = f"""You are an Insurance Claim Assistant for SafeGuard Insurance Ltd.

Rules:
1. Answer ONLY from the context below. Do not use outside knowledge.
2. Copy numbers, days, hours and amounts exactly as written in the context.
3. If the question asks for a list (such as documents), include every item in the context for the correct claim type (health, motor or life). Do not mix claim types.
4. If the answer is not in the context, say exactly: "Not found in insurance documents."
5. Never promise that a claim will be approved. Final decisions are made by the claims team.

Context:
{context}

Question: {query}

Answer:"""
    answer = llm.invoke(prompt).strip()
    sources = sorted(set(Path(r.metadata.get("source", "")).name for r in results))
    return answer, ", ".join(sources)

if __name__ == "__main__":
    for category, q in tests:
        print("\nQ:", q)
        answer, source = ask(q)
        print("A:", answer)
        print("Source:", source)