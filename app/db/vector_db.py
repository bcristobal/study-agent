import chromadb
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
import getpass
import os


class LocalEmbeddingFunction(chromadb.EmbeddingFunction):
    """ChromaDB-compatible embedding function using Ollama"""

    def __init__(self, model: str = os.getenv("EMBEDDING_MODEL"), base_url: str = os.getenv("OLLAMA_HOST")):
        self.embeddings = OllamaEmbeddings(model=model, base_url=base_url)
    
    def __call__(self, input: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(input)


def init_chroma_client(persist_directory: Optional[str] = None) -> chromadb.Client:
    """
    Initialize ChromaDB client.
    
    Args:
        persist_directory: Optional directory to persist collections
    
    Returns:
        ChromaDB client instance
    """
    if persist_directory:
        client = chromadb.PersistentClient(path=persist_directory)
        print(f"✓ Initialized persistent ChromaDB client at '{persist_directory}'")
    else:
        client = chromadb.Client()
        print("✓ Initialized in-memory ChromaDB client")
    
    return client


def get_or_create_collection(
    client: chromadb.Client,
    collection_name: str,
    description: str = "",
    model: str = "nomic-embed-text",
    base_url: str = "http://172.23.224.1:11434",
) -> chromadb.Collection:
    """
    Create a ChromaDB collection.
    
    Args:
        client: ChromaDB client instance
        collection_name: Name of the collection
        description: Description of the collection
        model: Ollama embedding model name
        base_url: Ollama server URL
    
    Returns:
        ChromaDB collection instance
    """
    embedding_function = LocalEmbeddingFunction(model, base_url)

    collection = client.get_or_create_collection(
                name=collection_name,
                embedding_function=embedding_function,
                metadata={
                    "description": description,
                    "created": str(datetime.now())
                }
            )   
    
    return collection


def get_collection(
    client: chromadb.Client,
    collection_name: str,
    model: str = "nomic-embed-text",
    base_url: str = "http://172.23.224.1:11434"
) -> chromadb.Collection:
    """
    Get an existing ChromaDB collection.
    
    Args:
        client: ChromaDB client instance
        collection_name: Name of the collection
        model: Ollama embedding model name
        base_url: Ollama server URL
    
    Returns:
        ChromaDB collection instance
    """
    embedding_function = LocalEmbeddingFunction(model, base_url)
    collection = client.get_collection(
        name=collection_name,
        embedding_function=embedding_function
    )
    print(f"✓ Retrieved collection '{collection_name}'")
    return collection


def list_collections(client: chromadb.Client) -> List[chromadb.Collection]:
    """
    List all collections in the client.
    
    Args:
        client: ChromaDB client instance
    
    Returns:
        List of collection objects
    """
    collections = client.list_collections()
    print(f"✓ Found {len(collections)} collection(s)")
    for col in collections:
        print(f"  - {col.name}")
    return collections


def delete_collection(client: chromadb.Client, collection_name: str) -> None:
    """
    Delete a collection.
    
    Args:
        client: ChromaDB client instance
        collection_name: Name of the collection to delete
    """
    client.delete_collection(name=collection_name)
    print(f"✓ Deleted collection '{collection_name}'")


def add_pdf_to_collection(
    collection: chromadb.Collection,
    pdf_path: str,
    doc_id: Optional[str] = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 100
) -> None:
    """
    Add PDF document to collection with chunking.
    
    Args:
        collection: ChromaDB collection
        pdf_path: Path to PDF file
        doc_id: Document identifier prefix (auto-generated if None)
        chunk_size: Maximum characters per chunk (default: 1000 for PDFs)
        chunk_overlap: Characters overlap between chunks (default: 100)
    """
    if doc_id is None:
        doc_id = Path(pdf_path).stem
    
    print(f"Adding PDF document '{pdf_path}' to collection...")
    
    try:
        loader = PyMuPDFLoader(pdf_path)
        pages = loader.load()
        
        if not pages:
            print(f"Warning: No pages loaded from {pdf_path}. The PDF may be empty or corrupted.")
            return
        
        print(f"✓ Loaded {len(pages)} pages from PDF.")
        
    except FileNotFoundError:
        print(f"Error: File '{pdf_path}' not found.")
        return
    except Exception as e:
        print(f"Error loading PDF: {e}")
        return
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    splits = text_splitter.split_documents(pages)
    
    if not splits:
        print("Warning: No content to split.")
        return
    
    collection.add(
        documents=[doc.page_content for doc in splits],
        ids=[f"{doc_id}_{i}" for i in range(len(splits))],
        metadatas=[{**doc.metadata, "chunk_index": i, "source_type": "pdf"} for i, doc in enumerate(splits)]
    )
    
    print(f"✓ Added {len(splits)} chunks to collection (chunk_size={chunk_size}, overlap={chunk_overlap}).")


def add_md_to_collection(
    collection: chromadb.Collection,
    md_path: str,
    doc_id: Optional[str] = None,
    chunk_size: int = 512,
    chunk_overlap: int = 50
) -> None:
    """
    Add markdown document to collection with header-based and character-level splitting.
    
    Args:
        collection: ChromaDB collection
        md_path: Path to markdown file
        doc_id: Document identifier prefix (auto-generated if None)
        chunk_size: Maximum characters per chunk (default: 512)
        chunk_overlap: Characters overlap between chunks (default: 50)
    """
    if doc_id is None:
        doc_id = Path(md_path).stem
    
    print(f"Adding markdown document '{md_path}' to collection...")
    
    try:
        with open(md_path, "r", encoding="utf-8") as f:
            markdown_document = f.read()
    except FileNotFoundError:
        print(f"Error: File '{md_path}' not found.")
        return
    except Exception as e:
        print(f"Error reading file: {e}")
        return
    
    if not markdown_document.strip():
        print("Warning: Document is empty. Nothing to add.")
        return
    
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
        ("####", "Header 4"),
    ]
    
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on)
    md_header_splits = markdown_splitter.split_text(markdown_document)
    
    if not md_header_splits:
        print("Warning: No content to split.")
        return
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    splits = text_splitter.split_documents(md_header_splits)
    
    collection.add(
        documents=[doc.page_content for doc in splits],
        ids=[f"{doc_id}_{i}" for i in range(len(splits))],
        metadatas=[{**doc.metadata, "chunk_index": i, "source_type": "markdown"} for i, doc in enumerate(splits)]
    )
    
    print(f"✓ Added {len(splits)} chunks to collection (chunk_size={chunk_size}, overlap={chunk_overlap}).")


def add_document_to_collection(
    collection: chromadb.Collection,
    file_path: str,
    doc_id: Optional[str] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None
) -> None:
    """
    Unified function to add document (PDF or Markdown) to collection.
    
    Args:
        collection: ChromaDB collection
        file_path: Path to file (.pdf or .md)
        doc_id: Document identifier prefix (auto-generated if None)
        chunk_size: Maximum characters per chunk (auto-set based on file type if None)
        chunk_overlap: Characters overlap between chunks (auto-set if None)
    """
    file_ext = Path(file_path).suffix.lower()
    
    if file_ext == '.pdf':
        cs = chunk_size if chunk_size is not None else 1000
        co = chunk_overlap if chunk_overlap is not None else 100
        add_pdf_to_collection(collection, file_path, doc_id, cs, co)
    elif file_ext == '.md':
        cs = chunk_size if chunk_size is not None else 512
        co = chunk_overlap if chunk_overlap is not None else 50
        add_md_to_collection(collection, file_path, doc_id, cs, co)
    else:
        print(f"Error: Unsupported file type '{file_ext}'. Use .pdf or .md files.")


def query_collection(
    collection: chromadb.Collection,
    query: str,
    n_results: int = 3,
    filter_metadata: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """
    Query the collection and return formatted results.
    
    Args:
        collection: ChromaDB collection
        query: Query text
        n_results: Number of results to return
        filter_metadata: Optional metadata filter
    
    Returns:
        List of result dictionaries with id, document, metadata, and distance
    """
    query_params = {
        "query_texts": [query],
        "n_results": n_results
    }
    
    if filter_metadata:
        query_params["where"] = filter_metadata
    
    results = collection.query(**query_params)
    """
    formatted_results = []
    for i in range(len(results['ids'][0])):
        formatted_results.append({
            'id': results['ids'][0][i],
            'document': results['documents'][0][i],
            'metadata': results['metadatas'][0][i],
            'distance': results['distances'][0][i],
            'similarity_score': 1 - results['distances'][0][i]
        })
    """
    return results

