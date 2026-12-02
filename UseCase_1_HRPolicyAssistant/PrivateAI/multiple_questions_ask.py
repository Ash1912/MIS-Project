from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="db", embedding_function=embeddings)
llm = OllamaLLM(model="llama3.2")

def ask(query):
    # Similarity search: find the 3 most relevant chunks
    results = db.similarity_search(query, k=3)
    context = "\n".join([r.page_content for r in results])

    prompt = f"""
Answer using company policy only. If the answer is not in the context,
say "Not found in company documents."

Context:
{context}

Question:
{query}
"""
    return llm.invoke(prompt)

questions = [
    "How many casual leaves are allowed?",
    "What is maternity leave policy?",
    "What is notice period?",
    "What is travel reimbursement policy?",
    "What is per-diem allowance?",
    "How many training hours are mandatory?",
]
for q in questions:
    print("\nQ:", q)
    print("A:", ask(q))