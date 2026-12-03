from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Load all PDFs from KnowledgeBase
documents = []
for pdf in Path("KnowledgeBase").glob("*.pdf"):
    loader = PyPDFLoader(str(pdf))
    documents.extend(loader.load())
    print("Loaded:", pdf.name)
print("Total pages loaded:", len(documents))

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(documents)
print("Total chunks created:", len(docs))

# 3. Create embeddings (runs locally)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. Store in ChromaDB
db = Chroma.from_documents(docs, embeddings, persist_directory="db")
print("Vector database created in folder: db")