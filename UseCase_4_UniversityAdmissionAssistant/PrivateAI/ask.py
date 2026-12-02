from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=embeddings)
llm = OllamaLLM(model="llama3.2")

def ask(query):
    results = db.similarity_search(query, k=3)
    context = "\n".join([r.page_content for r in results])

    prompt = f"""
You are a University Admission Assistant.
Answer using the university documents only. If the answer is not in the
context, say "Not found in university documents."

Context:
{context}

Question:
{query}
"""
    answer = llm.invoke(prompt)
    sources = set(r.metadata.get("source", "") for r in results)
    return answer, sources

questions = [
    "What is the eligibility criteria for UG admission?",
    "What is the last date to apply?",
    "What documents are required for admission?",
    "What is the fee for MBA?",
    "What scholarships are available?",
    "What is the hostel fee?",
    "What is the refund policy?",
]

for q in questions:
    print("\nQ:", q)
    answer, sources = ask(q)
    print("A:", answer)
    print("Source:", sources)