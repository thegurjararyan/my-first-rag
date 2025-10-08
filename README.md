# My First RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about your ebook collection using local embeddings and a free LLM API.

## Features

- 📚 **Ebook Support**: Supports EPUB and PDF files
- 🔍 **Local Vector Search**: Uses FAISS with free HuggingFace embeddings
- 🤖 **AI-Powered Responses**: Integrates with OpenRouter for free LLM access
- 💬 **Streamlit Interface**: Clean web-based chat interface
- ⚡ **No API Costs**: Free embeddings and optional free LLM tier

## Quick Start

### 1. Clone and Setup
```bash
git clone https://github.com/your-username/my-first-rag.git
cd my-first-rag
python -m venv venv
venv\Scripts\activate  # On Windows
pip install -r requirements.txt
```

### 2. Add Your API Key
Create a `.env` file:
```
OPENROUTER_API_KEY=your_api_key_here
```

Get a free API key from [OpenRouter](https://openrouter.ai/keys).

### 3. Add Your Books
Place your EPUB and PDF files in the `ebooks/` folder.

### 4. Process Documents
```bash
python process_documents.py
```

### 5. Run the Chat App
```bash
streamlit run chat_app.py
```

Open http://localhost:8501 in your browser.

## Requirements

- Python 3.8+
- Books in EPUB or PDF format
- OpenRouter API key (free tier available)

## Dependencies

- streamlit
- langchain-community
- faiss-cpu
- sentence-transformers
- python-dotenv
- ebooklib
- beautifulsoup4
- requests
- pypdf

## How It Works

1. **Document Processing**: Extracts text from EPUB/PDF files and splits into chunks
2. **Vector Embeddings**: Creates semantic embeddings using HuggingFace models
3. **Vector Database**: Stores embeddings in FAISS for fast similarity search
4. **Query Processing**: Finds relevant text chunks for user questions
5. **AI Response**: Uses retrieved context to generate answers via OpenRouter

## Architecture

- **Frontend**: Streamlit web app
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (free, local)
- **Vector Store**: FAISS (local file-based)
- **LLM**: OpenRouter API (GPT-4o or other models)

## Troubleshooting

- **"Vector database not found"**: Run `python process_documents.py` first
- **API key errors**: Check your `.env` file and API key validity
- **Import errors**: Ensure all dependencies are installed

## Contributing

Feel free to submit issues and enhancement requests!

## License

MIT License