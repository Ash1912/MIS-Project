from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=embeddings)
llm = OllamaLLM(model="llama3.2")

tests = [
    ("Process", "What are the interview rounds?"),
    ("Process", "How long does it take to receive the offer letter?"),
    ("Eligibility", "What is the eligibility for Software Engineer?"),
    ("Salary", "What is the salary for a Software Engineer fresher?"),
    ("Referral", "What is the employee referral bonus?"),
    ("Joining", "What documents are required at joining?"),
    ("Probation", "What is the probation period?"),
]

def ask(query):
    results = db.similarity_search(query, k=3)
    context = "\n".join(r.page_content for r in results)
    prompt = f"""
You are a Recruitment Assistant for TechNova Solutions Ltd.
Answer using the company recruitment documents only. If the answer is not
in the context, say "Not found in company documents."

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