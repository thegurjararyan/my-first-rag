import streamlit as st
import os
import requests
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

class OpenRouterLLM:
    def __init__(self, api_key, model_name="openai/gpt-4o"):
        self.api_key = api_key
        self.model_name = model_name
        self.url = "https://openrouter.ai/api/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    def generate_response(self, prompt, context=""):
        full_prompt = f"""Use the following context from ebooks to answer the question. If you can't find the answer in the context, say so clearly.

Context from books:
{context}

Question: {prompt}

Answer based on the books:"""

        data = {
            "model": self.model_name,
            "messages": [
                {"role": "user", "content": full_prompt}
            ],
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
def load_vectorstore():
    """Load the vector database"""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    vectorstore = FAISS.load_local(
        "./faiss_db",
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore

def main():
    st.set_page_config(page_title="My Ebooks Assistant", page_icon="📚")
    
    st.title("📚 My Ebooks RAG Assistant")
    st.write("Ask questions about your ebook collection!")
    
    # Check if vector database exists
    if not os.path.exists("./faiss_db"):
        st.error("Vector database not found! Please run process_documents.py first.")
        st.info("1. Put your EPUB files in 'ebooks' folder\n2. Run: python process_documents.py")
        return
    
    # Check API key (try both OPENROUTER_API_KEY and OPENAI_API_KEY)
    api_key = os.getenv("OPENROUTER_API_KEY") 
    if not api_key:
        st.error("OpenRouter API key not found! Add OPENROUTER_API_KEY (or OPENAI_API_KEY) to your .env file")
        st.info("Get your free API key from: https://openrouter.ai/keys")
        return
    
    # Initialize components
    try:
        vectorstore = load_vectorstore()
        llm = OpenRouterLLM(api_key=api_key)
        st.success("✅ System loaded successfully!")
    except Exception as e:
        st.error(f"Error loading system: {e}")
        return
    
    # Chat interface
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask about your ebooks..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Searching through your books..."):
                try:
                    # Find relevant documents
                    docs = vectorstore.similarity_search(prompt, k=3)
                    context = "\n\n".join([doc.page_content for doc in docs])
                    
                    # Generate response
                    response = llm.generate_response(prompt, context)
                    st.markdown(response)
                    
                    # Show sources
                    if docs:
                        st.markdown("---")
                        st.markdown("**Sources:**")
                        for i, doc in enumerate(docs[:2]):
                            source = doc.metadata.get('source', 'Unknown')
                            title = doc.metadata.get('title', 'Unknown Book')
                            st.markdown(f"*Source {i+1}:* {title} - {source}")
                    
                    # Add to chat history
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

    # Sidebar with info
    with st.sidebar:
        st.markdown("### 🔧 System Info")
        st.markdown("- **Embeddings**: Free HuggingFace model")
        st.markdown("- **LLM**: OpenRouter (free tier)")
        st.markdown("- **Vector DB**: FAISS (local)")
        
        st.markdown("### 📖 Usage Tips")
        st.markdown("- Ask specific questions about your books")
        st.markdown("- Try: 'What does book X say about Y?'")
        st.markdown("- Use quotes for exact phrases")

if __name__ == "__main__":
    main()