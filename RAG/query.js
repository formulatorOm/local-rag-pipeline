import { QdrantVectorStore } from "@langchain/qdrant";
import { HuggingFaceTransformersEmbeddings } from "@langchain/community/embeddings/huggingface_transformers";
import OpenAI from "openai";
import dotenv from "dotenv";

dotenv.config({ path: '../.env' });

const client = new OpenAI({
    apiKey: process.env.GROQ_API_KEY,
    baseURL: "https://api.groq.com/openai/v1",
});

async function query(userQuery) {
    // 1. Initialize the same embeddings model used during indexing
    const embeddings = new HuggingFaceTransformersEmbeddings({
        model: "Xenova/all-MiniLM-L6-v2",
    });

    // 2. Connect to the existing Qdrant collection
    const vectorStore = await QdrantVectorStore.fromExistingCollection(
        embeddings, // 1st argument MUST be the embeddings model
        {
            url: "http://localhost:6333",
            collectionName: "green-Indexing", // matches the indexed collection name
        }
    );

    // 3. Search top 5 relevant document chunks
    console.log(`Searching relevant chunks for: "${userQuery}"...`);
    const vectorRetriever = vectorStore.asRetriever({ k: 5 });
    const results = await vectorRetriever.invoke(userQuery);

    console.log(`Found ${results.length} relevant chunks. Generating answer with LLM...\n`);

    // 4. Build prompt with retrieved context
    const contextText = results
        .map((e) => `[Page ${e.metadata?.loc?.pageNumber || "N/A"}]:\n${e.pageContent}`)
        .join("\n\n---\n\n");

    const SYSTEM_PROMPT = `
You are an expert tutor answering questions based ONLY on the provided notes.
Do not make up facts. Answer clearly and concisely using the provided context.

Context from Document:
${contextText}
`;

    // 5. Ask LLM to generate the final answer
    const llmResponse = await client.chat.completions.create({
        model: "openai/gpt-oss-120b",
        messages: [
            { role: "system", content: SYSTEM_PROMPT },
            { role: "user", content: userQuery },
        ],
    });

    console.log("=== LLM Response ===");
    console.log(llmResponse.choices[0].message.content);
}

query("what is Reported Speech");
