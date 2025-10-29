"""
Requirements (install with pip if needed):
pip install langchain openai faiss-cpu tiktoken

Note: Depending on your LangChain version the import paths may vary slightly.
This script uses:
 - langchain.embeddings.openai.OpenAIEmbeddings with model "text-embedding-3-large" (OpenAI multilingual embeddings)
 - langchain.vectorstores.FAISS
 - langchain.text_splitter.RecursiveCharacterTextSplitter
 - langchain.chains.RetrievalQA (RAG)
 - langchain.chat_models.ChatOpenAI for LLM (user requested gpt-4o)
"""

import os
from pathlib import Path
from typing import List, Dict, Any

from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# LLM imports per user's request
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

def read_urdu_file(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 100) -> List[Document]:
    """
    Split the text into chunks. Adjust chunk_size/up for longer/shorter segments.
    For Urdu it's okay to use character-based splitter.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", "؟", "!", " "]
    )
    texts = splitter.split_text(text)
    docs = [Document(page_content=t, metadata={"source": "output\\UR23510.txt", "chunk": i})
            for i, t in enumerate(texts)]
    return docs

def create_embeddings_and_vectorstore(
    docs: List[Document],
    embeddings_model_name: str = "text-embedding-3-large",
    vectorstore_dir: str = "store/vectore"
) -> FAISS:
    """
    - Creates OpenAI embeddings (multilingual) for each chunk
    - Prints embeddings (numpy-like lists) before storing
    - Builds FAISS vector store and saves it to disk
    """
    # Initialize OpenAI embeddings
    embeddings = OpenAIEmbeddings(model=embeddings_model_name)

    # Extract raw texts to compute embeddings (and print)
    raw_texts = [d.page_content for d in docs]
    print(f"Number of chunks to embed: {len(raw_texts)}")

    # Compute embeddings for printing
    print("\nComputing embeddings (printing first few vectors truncated) ...\n")
    embedded_vectors = embeddings.embed_documents(raw_texts)  # returns list[list[float]]
    for i, vec in enumerate(embedded_vectors):
        # Print only first 8 values per embedding for readability; remove slicing to print full vector.
        truncated = vec[:8]
        print(f"Chunk {i} embedding (first 8 dims): {truncated} ... (length {len(vec)})")

    # Build FAISS vectorstore (LangChain will call the embedder again internally).
    # To attach the metadata, pass docs and embeddings object.
    vectorstore = FAISS.from_documents(docs, embeddings)

    # Ensure directory exists and save local
    Path(vectorstore_dir).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(vectorstore_dir)
    print(f"\nVector store saved to: {vectorstore_dir}\n")
    return vectorstore

def similarity_search_and_print(vectorstore: FAISS, query: str, k: int = 5):
    """
    Perform similarity search using the vectorstore and print retrieved docs with scores.
    FAISS returns (Document, score) pairs via similarity_search_with_score.
    Note: FAISS distance is L2 by default; smaller = closer. We'll convert to a simple similarity measure.
    """
    print(f"Performing similarity search for query: {query}\n")
    results = vectorstore.similarity_search_with_score(query, k=k)

    for i, (doc, score) in enumerate(results):
        # FAISS returns distances (squared L2) usually; to present more intuitive numbers we can show both.
        print(f"Result {i+1}:")
        print(f"  Score (raw distance): {score}")
        # Show a short preview of the document chunk
        preview = doc.page_content.strip().replace("\n", " ")
        if len(preview) > 240:
            preview = preview[:240] + "..."
        print(f"  Preview: {preview}")
        print(f"  Metadata: {doc.metadata}\n")

def create_rag_and_query(vectorstore: FAISS, llm_model_config: Dict[str, Any], query: str):
    """
    Create a RetrievalQA chain (RAG) using the ChatOpenAI model the user specified and run it.
    Also print retrieved source documents from the chain.
    """
    # instantiate ChatOpenAI with user's provided config
    llm = ChatOpenAI(**llm_model_config)

    # Retriever from vectorstore (default search params)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    # Build a RetrievalQA chain that returns source documents
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # simple "stuff" chain to include retrieved docs directly
        retriever=retriever,
        return_source_documents=True
    )

    # Run the chain
    print("Running RAG (RetrievalQA) ...\n")
    response = qa_chain({"query": query})

    # Response typically contains 'result' string and 'source_documents' list
    result_text = response.get("result") or response.get("answer") or response
    print("RAG Answer:\n")
    print(result_text)
    print("\nSource documents returned by the chain:\n")

    source_docs = response.get("source_documents", [])
    for i, sd in enumerate(source_docs):
        preview = sd.page_content.strip().replace("\n", " ")
        if len(preview) > 300:
            preview = preview[:300] + "..."
        print(f"Source {i+1}:")
        print(f"  Preview: {preview}")
        print(f"  Metadata: {sd.metadata}\n")

def main():
    # ---- CONFIG ----
    input_file = r"output\UR23510.txt"
    vectorstore_dir = "store/vectore"

    # LLM config as requested by the user
    llm_config = {
        "model": "gpt-4o",
        "temperature": 0.0,
        "max_tokens": 500
    }

    # Query to test the retrieval/RAG (replace with an Urdu question relevant to your file)
    test_query = "what the name of book ?" # "What are the main points in this text?" in Urdu

    # ---- RUN ----
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")

    print("Reading input file ...")
    text = read_urdu_file(input_file)

    print("Splitting text into chunks ...")
    docs = chunk_text(text, chunk_size=800, chunk_overlap=120)

    print("Creating embeddings and vector store ...")
    vectorstore = create_embeddings_and_vectorstore(docs, embeddings_model_name="text-embedding-3-large", vectorstore_dir=vectorstore_dir)

    print("Performing similarity search (showing raw retriever outputs) ...")
    similarity_search_and_print(vectorstore, query=test_query, k=5)

    print("Creating RAG system and querying it ...")
    create_rag_and_query(vectorstore, llm_model_config=llm_config, query=test_query)

if __name__ == "__main__":
    main()
