"""
Long-Term Memory System with Vector Database for context storage and retrieval.
"""
import os
import uuid
import json
import logging
import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import Dict, List, Optional, Any
from datetime import datetime
import numpy as np

from config.settings import settings
from src.models import MemoryEntry, BusinessInput
from src.retrieval import BM25Index, CrossEncoderReranker, HybridRetriever

logger = logging.getLogger(__name__)


class VectorMemory:
    """
    Vector-based memory system for storing and retrieving contextual information.
    Combines ChromaDB dense vector search with BM25 lexical search via RRF
    and an optional Cross-Encoder reranking stage.
    """

    def __init__(
        self,
        persist_directory: str = None,
        collection_name: str = None,
        enable_reranker: Optional[bool] = None,
    ):
        self.persist_directory = persist_directory or settings.VECTOR_DB["persist_directory"]
        self.collection_name = collection_name or settings.VECTOR_DB["collection_name"]

        # Ensure directory exists
        os.makedirs(self.persist_directory, exist_ok=True)

        # Initialize ChromaDB client
        self._client = chromadb.PersistentClient(path=self.persist_directory)

        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # In-memory cache for quick access
        self._cache: Dict[str, MemoryEntry] = {}

        # Modular hybrid retrieval components
        self._bm25_index = BM25Index()
        self._reranker = CrossEncoderReranker(enabled=enable_reranker)
        self._retriever = HybridRetriever(
            dense_search_fn=self._dense_retrieve,
            bm25_index=self._bm25_index,
            reranker=self._reranker,
        )
        self.last_retrieval_metrics: Dict[str, Any] = {}

        # Hydrate BM25 index from any existing persisted documents
        self._sync_bm25_from_collection()

    def _sync_bm25_from_collection(self) -> None:
        """Load persisted ChromaDB documents into the in-memory BM25 index."""
        try:
            total = self._collection.count()
            if total == 0:
                return
            existing = self._collection.get(include=["documents", "metadatas"])
            ids = existing.get("ids") or []
            docs = existing.get("documents") or []
            metadatas = existing.get("metadatas") or [{} for _ in ids]
            self._bm25_index.rebuild(list(zip(ids, docs, metadatas)))
        except Exception as exc:
            logger.warning("Failed to hydrate BM25 index from ChromaDB: %s", exc)

    def store(
        self,
        content: str,
        metadata: Dict[str, Any] = None,
        entry_id: str = None,
    ) -> str:
        """
        Store content in memory with optional metadata.

        Args:
            content: Text content to store
            metadata: Optional metadata dictionary
            entry_id: Optional custom ID (if None, generates UUID)

        Returns:
            ID of the stored entry
        """
        entry_id = entry_id or str(uuid.uuid4())
        timestamp = datetime.now().isoformat()

        # Prepare metadata for ChromaDB (must be flat)
        chroma_metadata = {
            "id": entry_id,
            "created_at": timestamp,
            "access_count": 0,
            **(metadata or {}),
        }

        # Convert any complex types to strings
        for key, value in chroma_metadata.items():
            if isinstance(value, (dict, list)):
                chroma_metadata[key] = json.dumps(value)
            elif not isinstance(value, (str, int, float, bool)):
                chroma_metadata[key] = str(value)

        # Add to ChromaDB
        self._collection.upsert(
            ids=[entry_id],
            documents=[content],
            metadatas=[chroma_metadata],
        )

        # Keep BM25 lexical index synchronized
        self._bm25_index.add_document(entry_id, content, chroma_metadata)

        # Create memory entry
        entry = MemoryEntry(
            id=entry_id,
            content=content,
            metadata=metadata or {},
            created_at=datetime.fromisoformat(timestamp),
        )

        # Cache the entry
        self._cache[entry_id] = entry

        return entry_id

    def _dense_retrieve(
        self,
        query: str,
        n_results: int = 5,
        filter_metadata: Dict[str, Any] = None,
    ) -> List[Dict[str, Any]]:
        """Execute dense ChromaDB vector search."""
        total = self._collection.count()
        if total == 0 or n_results <= 0:
            return []

        effective_n = min(n_results, total)

        where = None
        if filter_metadata:
            if len(filter_metadata) == 1:
                key, value = next(iter(filter_metadata.items()))
                where = {
                    key: {
                        "$eq": value
                        if isinstance(value, (str, int, float, bool))
                        else str(value)
                    }
                }
            else:
                where = {
                    "$and": [
                        {
                            key: {
                                "$eq": value
                                if isinstance(value, (str, int, float, bool))
                                else str(value)
                            }
                        }
                        for key, value in filter_metadata.items()
                    ]
                }

        results = self._collection.query(
            query_texts=[query],
            n_results=effective_n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        formatted_results = []
        if results and results["documents"] and results["documents"][0]:
            ids_row = results["ids"][0] if results.get("ids") else [""] * len(results["documents"][0])
            for i, doc in enumerate(results["documents"][0]):
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                distance = results["distances"][0][i] if results["distances"] else 0.0
                doc_id = metadata.get("id") or ids_row[i]

                # Convert similarity to score (1 - normalized distance)
                similarity_score = 1.0 - min(float(distance), 1.0)

                formatted_results.append(
                    {
                        "id": doc_id,
                        "content": doc,
                        "metadata": metadata,
                        "similarity_score": round(similarity_score, 6),
                        "distance": float(distance),
                    }
                )

                # Update access count in cache
                if doc_id in self._cache:
                    self._cache[doc_id].access_count += 1
                    self._cache[doc_id].accessed_at = datetime.now()

        return formatted_results

    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        filter_metadata: Dict[str, Any] = None,
        mode: Optional[str] = None,
        use_reranker: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant content based on query using hybrid retrieval
        (BM25 + dense ChromaDB via RRF) and optional cross-encoder reranking.

        Args:
            query: Search query
            n_results: Number of results to return
            filter_metadata: Optional metadata filters
            mode: Retrieval mode override ('hybrid', 'dense', 'bm25')
            use_reranker: Optional override for cross-encoder reranking

        Returns:
            List of relevant entries with fusion/rerank/similarity scores
        """
        outcome = self._retriever.retrieve_with_metrics(
            query=query,
            n_results=n_results,
            filter_metadata=filter_metadata,
            mode=mode,
            use_reranker=use_reranker,
        )
        self.last_retrieval_metrics = outcome["metrics"]
        return outcome["results"]

    def hybrid_search(
        self,
        query: str,
        n_results: int = 5,
        filter_metadata: Dict[str, Any] = None,
        use_reranker: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run hybrid search and return both results and latency/score metrics."""
        outcome = self._retriever.retrieve_with_metrics(
            query=query,
            n_results=n_results,
            filter_metadata=filter_metadata,
            mode="hybrid",
            use_reranker=use_reranker,
        )
        self.last_retrieval_metrics = outcome["metrics"]
        return outcome

    def retrieve_by_id(self, entry_id: str) -> Optional[MemoryEntry]:
        """
        Retrieve a specific entry by ID.

        Args:
            entry_id: ID of the entry to retrieve

        Returns:
            MemoryEntry if found, None otherwise
        """
        # Check cache first
        if entry_id in self._cache:
            entry = self._cache[entry_id]
            entry.access_count += 1
            entry.accessed_at = datetime.now()
            return entry

        # Query ChromaDB
        results = self._collection.get(ids=[entry_id], include=["documents", "metadatas"])

        if results and results["documents"]:
            content = results["documents"][0]
            metadata = results["metadatas"][0] if results["metadatas"] else {}

            entry = MemoryEntry(
                id=entry_id,
                content=content,
                metadata=metadata,
                access_count=metadata.get("access_count", 0) + 1,
                accessed_at=datetime.now(),
            )

            self._cache[entry_id] = entry
            return entry

        return None

    def delete(self, entry_id: str) -> bool:
        """
        Delete an entry from memory.

        Args:
            entry_id: ID of the entry to delete

        Returns:
            True if deleted, False if not found
        """
        try:
            self._collection.delete(ids=[entry_id])
            self._bm25_index.remove_document(entry_id)
            if entry_id in self._cache:
                del self._cache[entry_id]
            return True
        except Exception:
            return False

    def update(
        self,
        entry_id: str,
        content: str = None,
        metadata: Dict[str, Any] = None,
    ) -> bool:
        """
        Update an existing entry.

        Args:
            entry_id: ID of the entry to update
            content: New content (if None, keeps existing)
            metadata: New metadata (if None, keeps existing)

        Returns:
            True if updated, False if not found
        """
        existing = self.retrieve_by_id(entry_id)
        if not existing:
            return False

        new_content = content or existing.content
        new_metadata = metadata or existing.metadata

        # Update in ChromaDB
        chroma_metadata = {
            "id": entry_id,
            "created_at": existing.created_at.isoformat(),
            "access_count": existing.access_count,
            **new_metadata,
        }
        for key, value in chroma_metadata.items():
            if isinstance(value, (dict, list)):
                chroma_metadata[key] = json.dumps(value)
            elif not isinstance(value, (str, int, float, bool)):
                chroma_metadata[key] = str(value)

        self._collection.upsert(
            ids=[entry_id],
            documents=[new_content],
            metadatas=[chroma_metadata],
        )
        self._bm25_index.add_document(entry_id, new_content, chroma_metadata)

        # Update cache
        self._cache[entry_id] = MemoryEntry(
            id=entry_id,
            content=new_content,
            metadata=new_metadata,
            created_at=existing.created_at,
            accessed_at=existing.accessed_at,
            access_count=existing.access_count,
        )

        return True

    def clear(self):
        """Clear all entries from memory."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._bm25_index.clear()
        self._cache.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        return {
            "total_entries": self._collection.count(),
            "bm25_entries": len(self._bm25_index),
            "collection_name": self.collection_name,
            "persist_directory": self.persist_directory,
            "cache_size": len(self._cache),
            "retrieval_mode": settings.RETRIEVAL.get("mode", "hybrid"),
            "reranker_enabled": self._reranker.enabled,
            "last_retrieval_metrics": self.last_retrieval_metrics,
            "most_accessed": self._get_most_accessed(5),
        }
    
    def _get_most_accessed(self, n: int) -> List[Dict[str, Any]]:
        """Get the most accessed entries."""
        sorted_cache = sorted(
            self._cache.values(), 
            key=lambda x: x.access_count, 
            reverse=True
        )
        return [
            {
                "id": entry.id,
                "content": entry.content[:100] + "..." if len(entry.content) > 100 else entry.content,
                "access_count": entry.access_count
            }
            for entry in sorted_cache[:n]
        ]
    
    def store_conversation_turn(self, workflow_id: str, agent: str, 
                                content: str, metadata: Dict[str, Any] = None) -> str:
        """
        Store a conversation turn in memory.
        
        Args:
            workflow_id: ID of the workflow
            agent: Name of the agent
            content: Content of the message
            metadata: Additional metadata
            
        Returns:
            ID of the stored entry
        """
        return self.store(
            content=content,
            metadata={
                "type": "conversation",
                "workflow_id": workflow_id,
                "agent": agent,
                **(metadata or {})
            }
        )
    
    def retrieve_workflow_context(self, workflow_id: str, 
                                  n_results: int = 10) -> List[Dict[str, Any]]:
        """
        Retrieve all context related to a specific workflow.
        
        Args:
            workflow_id: ID of the workflow
            n_results: Maximum number of results
            
        Returns:
            List of relevant entries
        """
        return self.retrieve(
            query=f"workflow:{workflow_id}",
            n_results=n_results,
            filter_metadata={"workflow_id": workflow_id}
        )
    
    def store_business_input(self, business_input: BusinessInput, 
                             workflow_id: str) -> str:
        """
        Store business input in memory.
        
        Args:
            business_input: Business input object
            workflow_id: ID of the workflow
            
        Returns:
            ID of the stored entry
        """
        content = f"""
Company: {business_input.company_description}
Product: {business_input.product_details}
Target Audience: {business_input.target_audience}
Goals: {', '.join(business_input.goals)}
Constraints: {', '.join(business_input.constraints) if business_input.constraints else 'None'}
Budget: {business_input.budget or 'Not specified'}
Timeline: {business_input.timeline or 'Not specified'}
"""
        return self.store(
            content=content,
            metadata={
                "type": "business_input",
                "workflow_id": workflow_id
            }
        )
    
    def semantic_search(self, query: str, workflow_id: str = None, 
                        n_results: int = 5) -> List[Dict[str, Any]]:
        """
        Perform semantic search across memory.
        
        Args:
            query: Search query
            workflow_id: Optional workflow ID to filter by
            n_results: Number of results to return
            
        Returns:
            List of relevant entries
        """
        filter_metadata = {"workflow_id": workflow_id} if workflow_id else None
        return self.retrieve(query, n_results, filter_metadata)


# Global memory instance
vector_memory = VectorMemory()