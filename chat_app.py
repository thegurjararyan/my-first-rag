import streamlit as st
import requests
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

class OpenRouterLLM:
    def __init__(self, api_key, model_name="openai/gpt-4o-mini"):
        self.api_key = api_key
        self.model_name = model_name
        self.url = "https://openrouter.ai/api/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    def generate_response(self, prompt, context=""):
        full_prompt = f"""Use the following context from the uploaded documents to answer the question. 
If you can't find the answer in the context, say so clearly.

Context:
{context}

Question: {prompt}

Answer:"""

        data = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": full_prompt}],
            "max_tokens": 1000,
            "temperature": 0.1
        }
        
        try:
            response = requests.post(self.url, headers=self.headers, json=data)
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except Exception as e:
            return f"Error: {str(e)}"

@st.cache_resource
def get_embeddings():
    """Initialize embeddings model once"""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )

def extract_text_from_pdf(pdf_file):
    """Extract text from uploaded PDF"""
    try:
        pdf_reader = PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return None

def process_documents(pdf_files):
    """Process uploaded PDFs and create vector store"""
    all_text = ""
    
    # Extract text from all PDFs
    progress_bar = st.progress(0)
    for idx, pdf_file in enumerate(pdf_files):
        st.write(f"Processing: {pdf_file.name}")
        text = extract_text_from_pdf(pdf_file)
        if text:
            all_text += f"\n\n--- From {pdf_file.name} ---\n\n{text}"
        progress_bar.progress((idx + 1) / len(pdf_files))
    
    if not all_text:
        return None
    
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(all_text)
    
    st.write(f"Created {len(chunks)} text chunks")
    
    # Create vector store
    embeddings = get_embeddings()
    vectorstore = FAISS.from_texts(chunks, embeddings)
    
    return vectorstore

def main():
    st.set_page_config(page_title="PDF Chat Assistant", page_icon="📚")
    
    st.title("📚 PDF Chat Assistant")
    st.write("Upload your PDFs and ask questions!")
    
    # Sidebar for API key and file upload
    with st.sidebar:
        st.header("⚙️ Setup")
        
        # API Key input
        api_key = st.text_input(
            "Enter OpenRouter API Key:",
            type="password",
            help="Get free key from: https://openrouter.ai/keys"
        )
        
        st.markdown("---")
        
        # File uploader
        st.header("📁 Upload PDFs")
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload one or more PDF files to chat with"
        )
        
        if uploaded_files and st.button("Process Documents", type="primary"):
            with st.spinner("Processing your PDFs..."):
                vectorstore = process_documents(uploaded_files)
                if vectorstore:
                    st.session_state.vectorstore = vectorstore
                    st.session_state.messages = []  # Reset chat
                    st.success("✅ Documents processed! Start asking questions.")
                    st.rerun()
        
        st.markdown("---")
        st.markdown("### 💡 Tips")
        st.markdown("- Upload 1 or more PDFs")
        st.markdown("- Ask specific questions")
        st.markdown("- Try: 'Summarize the main points'")
    
    # Check if ready to chat
    if not api_key:
        st.info("👈 Enter your OpenRouter API key in the sidebar to get started")
        st.markdown("Get a free API key from [OpenRouter](https://openrouter.ai/keys)")
        return
    
    if "vectorstore" not in st.session_state:
        st.info("👈 Upload PDF files in the sidebar to begin")
        return
    
    # Initialize LLM
    llm = OpenRouterLLM(api_key=api_key)
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Find relevant documents
                    docs = st.session_state.vectorstore.similarity_search(prompt, k=3)
                    context = "\n\n".join([doc.page_content for doc in docs])
                    
                    # Generate response
                    response = llm.generate_response(prompt, context)
                    st.markdown(response)
                    
                    # Add to chat history
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

if __name__ == "__main__":
    main()
