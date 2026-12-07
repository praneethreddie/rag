import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from app.config import settings


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name="documents",
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
    )


def ingest_pdf(
    file_path: str,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> dict:
    loader = PyPDFLoader(file_path)
    pages = loader.load()

    filename = os.path.basename(file_path)
    for doc in pages:
        doc.metadata["source"] = filename
        # PyPDFLoader uses 0-indexed pages; convert to 1-indexed for citations
        doc.metadata["page"] = doc.metadata.get("page", 0) + 1

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)

    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)

    return {
        "filename": filename,
        "pages_loaded": len(pages),
        "chunks_indexed": len(chunks),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }