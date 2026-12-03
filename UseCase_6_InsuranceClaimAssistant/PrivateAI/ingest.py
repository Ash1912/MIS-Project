import shutil
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 0. Delete the old database so nothing is duplicated or outdated
if Path("db").exists():
    shutil.rmtree("db")
    print("Old database deleted")

# 1. Load PDFs and merge the pages of each PDF into one text
documents = []
for pdf in Path("KnowledgeBase").glob("*.pdf"):
    pages = PyPDFLoader(str(pdf)).load()
    full_text = "\n".join(p.page_content for p in pages)
    documents.append(Document(page_content=full_text, metadata={"source": pdf.name}))
    print("Loaded:", pdf.name, "| characters:", len(full_text))

# 2. Split into larger chunks with more overlap
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)
chunks = splitter.split_documents(documents)

# 3. Put the document name inside every chunk
for c in chunks:
    c.page_content = f"[Document: {c.metadata['source']}]\n{c.page_content}"
print("Total chunks created:", len(chunks))

# 4. Embeddings and ChromaDB
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma.from_documents(chunks, embeddings, persist_directory="db")
print("Vector database created in folder: db")