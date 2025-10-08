import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
import glob

load_dotenv()

def load_epub(file_path):
    """Extract text from EPUB file"""
    try:
        book = epub.read_epub(file_path)
        chapters = []
        
        for item in book.get_items():
            if item.get_type() == ebooklib.ITEM_DOCUMENT:
                soup = BeautifulSoup(item.get_content(), 'html.parser')
                text = soup.get_text()
                if text.strip():
                    chapters.append(Document(
                        page_content=text,
                        metadata={
                            "source": file_path,
                            "title": book.get_metadata('DC', 'title')[0][0] if book.get_metadata('DC', 'title') else "Unknown",
                            "chapter": item.get_name()
                        }
                    ))
        return chapters
    except Exception as e:
        print(f"Error reading EPUB {file_path}: {e}")
        return []

def process_ebooks(ebook_folder_path="./ebooks"):
    """Process all ebooks in a folder and create vector database"""
    
    print("Loading ebooks...")
    documents = []
    
    # Load EPUB files
    epub_files = glob.glob(os.path.join(ebook_folder_path, "*.epub"))
    for epub_file in epub_files:
        print(f"Processing: {epub_file}")
        chapters = load_epub(epub_file)
        documents.extend(chapters)
        print(f"  Added {len(chapters)} chapters")
    
    # Load PDF files
    pdf_files = glob.glob(os.path.join(ebook_folder_path, "*.pdf"))
    if pdf_files:
        try:
            pdf_loader = DirectoryLoader(ebook_folder_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
            pdf_docs = pdf_loader.load()
            documents.extend(pdf_docs)
            print(f"Added {len(pdf_docs)} PDF pages")
        except Exception as e:
            print(f"Error loading PDFs: {e}")
    
    if not documents:
        print("No documents found! Make sure you have .epub or .pdf files in the ebooks folder.")
        return None
    
    print(f"Total loaded: {len(documents)} document sections")
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=300,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks")
    
    # Use FREE local embeddings (no API key needed!)
    print("Loading embedding model (this might take a moment for first time)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    print("Creating vector database...")
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    
    # Save the database
    vectorstore.save_local("./faiss_db")
    print("Vector database created successfully!")
    print("Now you can run the chat app with: streamlit run chat_app.py")
    
    return vectorstore

if __name__ == "__main__":
    vectorstore = process_ebooks()