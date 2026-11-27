import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { HuggingFaceTransformersEmbeddings } from '@langchain/community/embeddings/huggingface_transformers';
import { QdrantVectorStore } from '@langchain/qdrant';

async function generateVectorEmbeddingsForFile(filepath) {
    // 1. Load the pdf content as Document
    const loader = new PDFLoader(filepath);
    const documents = await loader.load();
    console.log(`Loaded ${documents.length} page(s) from ${filepath}`);

    const embeddings = new HuggingFaceTransformersEmbeddings({
        model: 'Xenova/all-MiniLM-L6-v2',
    });

    // 3. Connect to Qdrant Vector Store and insert documents
    // (fromDocuments automatically creates the collection if it doesn't exist)
    console.log("Generating embeddings and indexing into Qdrant...");
    const vectorStore = await QdrantVectorStore.fromDocuments(
        documents,
        embeddings,
        {
            url: 'http://localhost:6333',
            collectionName: 'green-Indexing',
        }
    );

    console.log("✅ Vector embeddings stored in Qdrant successfully!");
}

generateVectorEmbeddingsForFile('Reported_Speech_Class10_Notes.pdf');
