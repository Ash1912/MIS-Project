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

query = "How many annual leaves are allowed?"
print("Q:", query)
print("A:", ask(query))