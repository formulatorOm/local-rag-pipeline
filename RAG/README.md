# 🧠 End-to-End Local RAG (Retrieval-Augmented Generation) Pipeline

An end-to-end, production-ready **Retrieval-Augmented Generation (RAG)** pipeline built with **Node.js**, **LangChain**, **Qdrant Vector Database**, **Local HuggingFace Embeddings** (`all-MiniLM-L6-v2`), and **Groq LLM**.

> **100% Free Embeddings**: Uses `@huggingface/transformers` to run the embedding model directly on your local machine with zero API cost, zero rate limits, and full data privacy.

---

## 📌 Table of Contents
- [What is RAG?](#-what-is-rag)
- [Why RAG over Fine-Tuning?](#-why-rag-over-fine-tuning)
- [System Architecture & Flow](#-system-architecture--flow)
  - [1. Ingestion & Indexing Pipeline](#1-ingestion--indexing-pipeline)
  - [2. Retrieval & Generation Pipeline](#2-retrieval--generation-pipeline)
- [Core Concepts Explained](#-core-concepts-explained)
  - [Vector Embeddings](#vector-embeddings)
  - [Vector Database (Qdrant)](#vector-database-qdrant)
  - [Cosine Similarity](#cosine-similarity)
- [Project Structure](#-project-structure)
- [Prerequisites](#-prerequisites)
- [Quickstart Guide](#-quickstart-guide)
- [Code Walkthrough](#-code-walkthrough)
- [Sample Execution](#-sample-execution)

---

## 📖 What is RAG?

Large Language Models (LLMs) are powerful, but they have two fundamental limitations:
1. **Knowledge Cutoff**: They cannot know information beyond their training date.
2. **Lack of Private Knowledge**: They have no access to your private company data, personal documents, or specific PDF notes.
3. **Hallucination**: When unsure, they generate plausible-sounding but factually wrong answers.

**RAG (Retrieval-Augmented Generation)** solves this by **grounding** the LLM with your custom knowledge base:
1. **Retrieve**: When a user asks a question, the system searches your private documents for the most semantically relevant paragraphs.
2. **Augment**: The system injects those relevant paragraphs into the prompt as context.
3. **Generate**: The LLM reads the context and generates a precise, factually accurate answer backed directly by your document.

---

## ⚖️ Why RAG over Fine-Tuning?

| Feature | RAG | Fine-Tuning |
| :--- | :--- | :--- |
| **Data Freshness** | Instant (just add new files to vector store) | Requires full retraining |
| **Cost** | Extremely low (free local embeddings + database) | High GPU/training costs |
| **Hallucination** | Minimal (answers are grounded in context) | High (model can still fabricate) |
| **Source Citation** | Shows exact page numbers & excerpts | Cannot cite specific sources |
| **Data Privacy** | Easily delete or update sensitive documents | Hard to selectively unlearn data |

---

## 🏗️ System Architecture & Flow

### 1. Ingestion & Indexing Pipeline
This pipeline processes the source document (`Reported_Speech_Class10_Notes.pdf`), converts it into high-dimensional numerical vectors, and indexes it into Qdrant.

```mermaid
flowchart TD
    A["📄 Source PDF Document<br/>(Reported_Speech_Class10_Notes.pdf)"] --> B["📑 PDFLoader<br/>(@langchain/community)"]
    B --> C["📦 Document Pages / Chunks<br/>(Text + Page Metadata)"]
    C --> D["🧠 Local Embedding Model<br/>(Xenova/all-MiniLM-L6-v2)"]
    D --> E["🔢 384-Dimensional Vectors<br/>[0.024, -0.081, 0.112, ...]"]
    E --> F[("🗄️ Qdrant Vector Database<br/>(localhost:6333)")]
    
    subgraph Storage ["Vector Store: 'green-Indexing'"]
        F --> G["Point ID"]
        F --> H["Vector: 384 dims"]
        F --> I["Payload: Page text + Metadata"]
    end

    style A fill:#e1f5fe,stroke:#0288d1,stroke-width:2px
    style D fill:#ede7f6,stroke:#512da8,stroke-width:2px
    style F fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
```

---

### 2. Retrieval & Generation Pipeline
When a user asks a question, this pipeline finds the most relevant document chunks and uses the LLM to generate an answer.

```mermaid
sequenceDiagram
    autonumber
    actor User as 👤 User
    participant App as ⚙️ query.js
    participant Model as 🧠 Local Embeddings
    participant Qdrant as 🗄️ Qdrant DB
    participant LLM as 🤖 Groq LLM (gpt-oss-120b)

    User->>App: "What is Reported Speech?"
    App->>Model: Convert query into 384-dim vector
    Model-->>App: Query Vector
    App->>Qdrant: Similarity Search (Cosine distance, top k=5)
    Qdrant-->>App: Top 5 Relevant Chunks with page numbers
    App->>App: Construct Grounded Prompt (Context + Question)
    App->>LLM: Send System Prompt with Document Context
    LLM-->>App: Grounded, Hallucination-Free Answer
    App-->>User: Final Answer with explanations & examples
```

---

## 🧩 Core Concepts Explained

### Vector Embeddings
Computers cannot understand human language directly. An **embedding model** converts words, sentences, or paragraphs into an array of numbers (a vector) such that pieces of text with similar meanings end up close to each other in mathematical space.
- *Example*: `"Direct speech uses quotes"` and `"Quotation marks are used in direct narration"` will have very close vector representations, even though they share different words.
- In this project, we use **`Xenova/all-MiniLM-L6-v2`**, which maps any piece of text into a **384-dimensional vector**.

### Vector Database (Qdrant)
Traditional relational databases (PostgreSQL, MySQL) index by exact values (IDs, names, dates). A **Vector Database** like [Qdrant](https://qdrant.tech/) indexes high-dimensional vectors and allows for lightning-fast **Approximate Nearest Neighbor (ANN)** searches across millions of vectors.

Each entry in Qdrant is called a **Point**:
- **ID**: Unique identifier.
- **Vector**: The 384 numbers representing the semantic meaning.
- **Payload**: The original text and metadata (source filename, page number).

### Cosine Similarity
To measure how relevant a document is to a query, Qdrant calculates the **Cosine Similarity** (the angle between the query vector and the document vectors):
$$\text{Cosine Similarity} = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$
- Value of `1.0`: Exact semantic match.
- Value of `0.0`: Completely unrelated.

---

## 📁 Project Structure

```text
GenAi/
├── RAG/
│   ├── Reported_Speech_Class10_Notes.pdf  # Source knowledge document (25 pages)
│   ├── docker-compose.yml                 # Qdrant Vector Database service definition
│   ├── indexing.js                        # Ingestion script: loads PDF, embeds, stores in Qdrant
│   ├── query.js                           # Retrieval script: searches Qdrant, calls LLM
│   └── README.md                          # RAG Documentation
├── .env.example                           # Example environment configuration
├── .gitignore                             # Git ignore rules (protects credentials & node_modules)
├── package.json                           # Project dependencies
└── README.md                              # Root project overview
```

---

## 🛠️ Prerequisites

1. **Node.js** (v18.0.0 or higher)
2. **Docker & Docker Compose** (for running Qdrant)
3. **Groq API Key** (Free from [console.groq.com](https://console.groq.com))

---

## 🚀 Quickstart Guide

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd <repo-folder>
```

### 2. Install dependencies
```bash
npm install --legacy-peer-deps
```

### 3. Configure Environment Variables
Create a `.env` file in the project root:
```bash
cp .env.example .env
```
Open `.env` and add your Groq API key:
```env
GROQ_API_KEY="gsk_your_groq_api_key_here"
```

### 4. Start Qdrant Vector Database
Run Docker Compose to spin up the Qdrant container:
```bash
cd RAG
docker compose up -d
```
> 💡 *Check Qdrant Web UI*: Open **[http://localhost:6333/dashboard](http://localhost:6333/dashboard)** in your browser.

### 5. Ingest and Index the Document
Run the indexing script:
```bash
node indexing.js
```
*Output:*
```text
Loaded 25 page(s) from Reported_Speech_Class10_Notes.pdf
Generating embeddings and indexing into Qdrant...
✅ Vector embeddings stored in Qdrant successfully!
```

### 6. Ask Questions (RAG Query)
Run the query script:
```bash
node query.js
```

---

## 🔍 Code Walkthrough

### 1. `RAG/indexing.js`
- **`PDFLoader`**: Extracts the text and page metadata for all 25 pages from `Reported_Speech_Class10_Notes.pdf`.
- **`HuggingFaceTransformersEmbeddings`**: Runs `all-MiniLM-L6-v2` locally on your CPU/GPU to embed each page into a 384-dimensional vector.
- **`QdrantVectorStore.fromDocuments`**: Automatically creates the `green-Indexing` collection in Qdrant and upserts all 25 vector points with their text payloads.

### 2. `RAG/query.js`
- **`fromExistingCollection`**: Connects to the already-populated `green-Indexing` collection.
- **`vectorStore.asRetriever({ k: 5 })`**: Converts the user's natural language question into a vector and searches Qdrant for the top 5 closest chunks.
- **Prompt Grounding**: Injects the retrieved chunks into a strict system prompt (`Do not answer anything beyond what is provided`).
- **`client.chat.completions.create`**: Sends the prompt to Groq's high-speed inference engine (`openai/gpt-oss-120b`) to return the final answer.

---

## 📊 Sample Execution

**Query**: `"what is Reported Speech"`

```text
Searching relevant chunks for: "what is Reported Speech"...
Found 5 relevant chunks. Generating answer with LLM...

=== LLM Response ===
Reported Speech (also called Indirect Narration) is the way we tell someone what another person said without using the exact words or quotation marks.

- Direct Speech – repeats the speaker’s exact words inside inverted commas.  
  Example: Rahul said, “I am very happy.”

- Indirect (Reported) Speech – conveys the meaning of those words in our own words, using a reporting verb (said, told, asked, etc.) and a connector such as that, if, whether, or to.  
  Example: Rahul said that he was very happy.

Thus, reported speech is the paraphrased form of a spoken statement, question, command, etc., presented in a sentence that does not contain the original quotation marks.
```

---

## 🛡️ License
ISC
