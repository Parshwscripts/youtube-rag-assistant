import os
from pinecone import Pinecone, ServerlessSpec
from langchain_community.embeddings import HuggingFaceEmbeddings

class VectorDBManager:
    def __init__(self):
        self.api_key = os.getenv("PINECONE_API_KEY")
        self.index_name = os.getenv("PINECONE_INDEX_NAME", "youtube-rag-index")
        self.pc = Pinecone(api_key=self.api_key)
        
        # Free-tier lightweight high-performance open-source embedding model
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    def get_or_create_index(self):
        """Ensures the serverless index exists within Pinecone clusters."""
        existing_indexes = [index.name for index in self.pc.list_indexes()]
        if self.index_name not in existing_indexes:
            self.pc.create_index(
                name=self.index_name,
                dimension=384, # Dimensions specific to all-MiniLM-L6-v2
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
        return self.pc.Index(self.index_name)

    def upsert_transcript(self, processed_chunks: list, video_id: str):
        """Vectorizes and loads textual segments labeled with descriptive source metadata."""
        index = self.get_or_create_index()
        vectors_to_upsert = []
        
        for idx, chunk in enumerate(processed_chunks):
            embedding = self.embeddings.embed_query(chunk["text"])
            unique_vector_id = f"{video_id}_chunk_{idx}"
            
            vectors_to_upsert.append((
                unique_vector_id,
                embedding,
                {
                    "text": chunk["text"],
                    "start": chunk["start"],
                    "video_id": video_id
                }
            ))
            
        # Group loads into batch operations to protect network limits
        batch_size = 100
        for i in range(0, len(vectors_to_upsert), batch_size):
            index.upsert(vectors=vectors_to_upsert[i:i + batch_size])

    def query_similarity(self, query: str, video_id: str, top_k: int = 4) -> list:
        """Retrieves targeted text context blocks strictly scoped to the video identifier."""
        index = self.get_or_create_index()
        query_vector = self.embeddings.embed_query(query)
        
        results = index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
            filter={"video_id": {"$eq": video_id}}
        )
        
        contexts = []
        for match in results.get("matches", []):
            if "metadata" in match:
                contexts.append(match["metadata"])
        return contexts