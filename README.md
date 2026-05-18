# 📊 Sales Intelligence RAG Agent

A full-stack AI-powered Sales Analysis tool built with **Python + Streamlit**, using **Gemini 2.0 Flash-Lite** as the LLM, **FAISS** for vector storage, and **Sentence Transformers** for embeddings.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
Streamlit Frontend (app.py)
    │
    ├── RAG Engine (utils/rag_engine.py)
    │       ├── Sentence Transformer (all-MiniLM-L6-v2) → Embeddings
    │       ├── FAISS Index (cosine similarity search)
    │       └── Context Builder (top-k chunk retrieval)
    │
    └── Gemini LLM (utils/gemini_llm.py)
            └── gemini-2.0-flash-lite  →  Final Answer
```

---

## 📁 Project Structure

```
sales_rag_agent/
├── app.py                   # Main Streamlit application
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── data/
│   └── sales_data.csv       # Sample sales dataset (60 rows)
└── utils/
    ├── __init__.py
    ├── rag_engine.py        # FAISS-based RAG engine
    └── gemini_llm.py        # Gemini API wrapper
```

---

## 🚀 Quick Start

### 1. Clone / download the project

```bash
cd sales_rag_agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your Gemini API Key

```bash
cp .env.example .env
# Edit .env and add your key:
# GEMINI_API_KEY=AIza...
```

> Get your free key at: https://aistudio.google.com/app/apikey

### 5. Run the app

```bash
streamlit run app.py
```

---

## 🔑 Getting a Gemini API Key

1. Visit [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Sign in with your Google account
3. Click **"Create API Key"**
4. Copy and paste it into the sidebar or `.env` file

---

## 💬 Features

| Feature | Details |
|---------|---------|
| **AI Chat** | Ask natural language questions about your sales data |
| **RAG Retrieval** | FAISS vector search returns the most relevant data chunks |
| **Conversation Memory** | Multi-turn chat with context preserved across turns |
| **Dashboard** | Interactive Plotly charts: monthly trends, region/product/salesperson breakdowns |
| **Data Explorer** | Filter, browse, and download the raw data |
| **Custom CSV Upload** | Bring your own sales CSV |
| **Suggested Questions** | One-click prompts to get started quickly |

---

## 📊 Sample Questions to Try

- *"What is the total revenue and profit?"*
- *"Which product generated the most profit?"*
- *"Who is the top-performing salesperson?"*
- *"How did revenue trend month over month?"*
- *"Compare Electronics vs Furniture category revenue"*
- *"Which customer segment contributes the most to revenue?"*
- *"What is the profit margin for each region?"*

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| LLM | Gemini 2.0 Flash-Lite |
| Embeddings | `all-MiniLM-L6-v2` (Sentence Transformers) |
| Vector DB | FAISS (CPU) |
| Data | Pandas |
| Charts | Plotly |

---

## 📝 Custom CSV Format

Your CSV should include these columns:

| Column | Type | Example |
|--------|------|---------|
| Date | Date | 2024-01-05 |
| Region | String | North |
| Product | String | Laptop Pro X1 |
| Category | String | Electronics |
| Salesperson | String | Alice Johnson |
| Units_Sold | Integer | 12 |
| Unit_Price | Float | 1299.99 |
| Revenue | Float | 15599.88 |
| Cost | Float | 9359.93 |
| Profit | Float | 6239.95 |
| Customer_Segment | String | Enterprise |
