# RAG-Based AI Chatbot using Google Gemini and Pinecone

This project is a **Retrieval-Augmented Generation (RAG)** chatbot built using Node.js. It enables users to query information from a large PDF document using natural language. The system uses **Google Gemini** for both content generation and embeddings, and **Pinecone** as the vector database for semantic search.

---

## 💡 Features

- ✅ Load and parse PDF documents using LangChain's PDFLoader  
- ✅ Chunk documents using `RecursiveCharacterTextSplitter`  
- ✅ Generate semantic embeddings using **Google Gemini's `text-embedding-004`**  
- ✅ Store embeddings in **Pinecone vector database**  
- ✅ Rephrase follow-up questions using Gemini's `generateContent`  
- ✅ Query top-K relevant document chunks from Pinecone  
- ✅ Answer user queries based on context using **Gemini's LLM**  
- ✅ Continuous CLI-based conversation with contextual memory  

---

## 📂 Project Structure

.
├── index.js # Main chatbot logic
├── DSA_SHEET_RAG.pdf # PDF document to be indexed
├── .env # Environment variables (API keys etc.)



---

## 🔧 Technologies Used

- **Node.js**
- **LangChain**
- **Google Generative AI (Gemini)**
- **Pinecone Vector DB**
- **readline-sync**
- **dotenv**

---

## 🧠 How It Works

1. Loads a PDF file and chunks it into 1000-character segments with overlap.
2. Generates embeddings using Gemini and stores them in Pinecone.
3. For every user query:
   - Rewrites the question into a standalone format using Gemini.
   - Embeds the question and searches for top-10 similar document chunks from Pinecone.
   - Uses Gemini again to answer based solely on those chunks.
