from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )


def retrieve(query: str, k: int = 5) -> list:
    vs = get_vectorstore()
    return vs.similarity_search(query, k=k)
