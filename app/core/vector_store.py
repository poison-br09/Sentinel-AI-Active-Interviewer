import chromadb
from chromadb.config import Settings
import uuid
import time
import logging
from typing import Dict, Any, List
from app.core.config import settings

logger = logging.getLogger(__name__)

class SentinelVectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)
        self.collection = self.client.get_or_create_collection(name="sentinel_observations")

    def add_observation(self, data: dict):
        """
        Add an observation to the vector store.
        data: {
            "timestamp": float,
            "content_type": "visual" | "audio",
            "text": str
        }
        """
        if not data or not data.get("text"):
            return

        # Create a unique ID
        obs_id = str(uuid.uuid4())
        
        # Prepare metadata
        metadata = {
            "timestamp": data["timestamp"],
            "content_type": data["content_type"]
        }

        self.collection.add(
            documents=[data["text"]],
            metadatas=[metadata],
            ids=[obs_id]
        )
        # In production using logger.debug might be better
        logger.debug(f"Stored {data['content_type']} observation: {data['text'][:50]}...")

    def query_context(self, query_text: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant context for a given topic.
        """
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        
        # Format results
        # results["documents"] is a list of lists (one list per query)
        if not results["documents"]:
            return []
            
        flat_docs = results["documents"][0]
        flat_metadatas = results["metadatas"][0]
        
        context_items = []
        for doc, meta in zip(flat_docs, flat_metadatas):
            context_items.append({
                "text": doc,
                "metadata": meta
            })
            
        return context_items

# Global instance
vector_store = SentinelVectorStore()
