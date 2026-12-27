import os

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from implementation.config import DB_NAME, KNOWLEDGE_BASE, get_embeddings


def fetch_documents():
    documents = []
    for folder in KNOWLEDGE_BASE.iterdir():
        if not folder.is_dir():
            continue
        loader = DirectoryLoader(
            str(folder), glob="**/*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
        )
        for doc in loader.load():
            doc.metadata["doc_type"] = folder.name
            documents.append(doc)
    return documents


def create_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(documents)


def create_embeddings(chunks):
    embeddings = get_embeddings()

    # Deletes the old collection before embedding again.
    if os.path.exists(DB_NAME):
        Chroma(persist_directory=DB_NAME, embedding_function=embeddings).delete_collection()

    vectorstore = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=DB_NAME
    )
    print(f"Vectorstore created with {vectorstore._collection.count():,} chunks")
    return vectorstore


if __name__ == "__main__":
    documents = fetch_documents()
    print(f"Loaded {len(documents)} documents")
    chunks = create_chunks(documents)
    print(f"Divided into {len(chunks)} chunks")
    create_embeddings(chunks)
    print("Ingestion complete")