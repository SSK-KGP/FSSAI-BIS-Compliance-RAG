import chromadb
from sentence_transformers import SentenceTransformer
import pymupdf
import os

print("Initializing ChromaDB and embedding model...")
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="fssai_regulations")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

def extract_and_chunk_pdf(pdf_path, chunk_size=1000, overlap=200):
    """Reads a PDF and splits the text into overlapping chunks."""
    doc = pymupdf.open(pdf_path)
    text = "".join([page.get_text("text") for page in doc]).strip()
    
    chunks = []
    # Create sliding window chunks to maintain legal context sentences
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks

def ingest_document(pdf_path):
    """Generates embeddings and stores the document chunks in ChromaDB."""
    if not os.path.exists(pdf_path):
        print(f"Error: Could not find {pdf_path}")
        return

    print(f"Processing {pdf_path}...")
    chunks = extract_and_chunk_pdf(pdf_path)
    
    if not chunks:
        print("No text found to extract.")
        return

    print(f"Generating embeddings for {len(chunks)} chunks...")
    embeddings = embedding_model.encode(chunks).tolist()

    filename = os.path.basename(pdf_path)
    ids = [f"{filename}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": filename} for _ in range(len(chunks))]
    
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )
    print(f"Successfully ingested {filename} into 'fssai_regulations' collection.\n")

if __name__ == "__main__":
    fssai_documents = [
        "Standards/Compendium_Packaging_V_ 02-04-2025.pdf",
        "Standards/Direction_Packaging_18_01_2022.pdf",
        "Standards/FSS_Packaging_Amendment Regulations2025 related to recycled plastics.pdf",
        "Standards/Gazette_Notification_Packaging_03_01_2019.pdf",
        "Standards/Gazette_Notification_Plastic_01_09_2022.pdf",
        "Standards/Gazette_Notification_Water_27_01_2022.pdf",
        "Standards/Guidelines for acceptance of recycled Polyethylene terephthalate_PET_as Food Contact Material(1).pdf",
        "Standards/Guidelines_rPET.pdf",
        "Standards/ilide.info-15495-2020-pr_3dff1fba6611167e2cea290f1deb36a8.pdf",
        "Standards/is.9845.1998.pdf"
    ]
    
    for doc_path in fssai_documents:
        ingest_document(doc_path)
        
    print("Database build complete. You can now run your Hybrid RAG Auditor!")