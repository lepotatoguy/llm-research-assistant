import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def ingest():
    docs = []
    papers_dir = "data/papers"

    for fname in sorted(os.listdir(papers_dir)):
        if not fname.endswith(".pdf"):
            continue
        paper_id = fname.replace(".pdf", "")
        loader = PyPDFLoader(os.path.join(papers_dir, fname))
        pages = loader.load()
        for page in pages:
            page.metadata["paper_id"] = paper_id
            page.metadata["source"] = fname
        docs.extend(pages)

    print(f"Loaded {len(docs)} pages from {len([f for f in os.listdir(papers_dir) if f.endswith('.pdf')])} PDFs")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"Ingested into ChromaDB at {CHROMA_DIR}")
    return vectorstore


if __name__ == "__main__":
    ingest()
