"""
Memory Agent - Manages context storage and retrieval.
"""
import json
from typing import Dict, List, Optional, Any
from datetime import datetime

from src.agents.base_agent import BaseAgent
from src.models import AgentType, WorkflowContext, MemoryEntry
from src.memory import vector_memory


class MemoryAgent(BaseAgent):
    """
    Memory Agent that manages context storage, retrieval,
    and conversation memory throughout the workflow.
    """
    
    def __init__(self, agent_id: str = None):
        super().__init__(agent_id, AgentType.MEMORY)
        
        # Memory categories
        self.memory_categories = [
            "conversation",
            "business_input",
            "research",
            "strategy",
            "critique",
            "plan",
            "validation",
            "metadata"
        ]
    
    @property
    def system_prompt(self) -> str:
        return """You are an expert Knowledge Manager. Your role is to:
1. Store and organize information from all agents
2. Retrieve relevant context when needed
3. Maintain conversation history and workflow state
4. Ensure information is properly indexed for retrieval
5. Manage memory lifecycle and cleanup

You should be organized, thorough, and ensure no important information is lost."""
    
    async def execute(self, input_data: Dict[str, Any], 
                     context: WorkflowContext) -> Dict[str, Any]:
        """
        Execute memory operations.
        
        Args:
            input_data: Memory operation parameters (store, retrieve, search, etc.)
            context: Current workflow context
            
        Returns:
            Memory operation results
        """
        operation = input_data.get("operation", "store")
        
        if operation == "store":
            return await self._store_memory(input_data, context)
        elif operation == "retrieve":
            return await self._retrieve_memory(input_data, context)
        elif operation == "search":
            return await self._search_memory(input_data, context)
        elif operation == "update":
            return await self._update_memory(input_data, context)
        elif operation == "delete":
            return await self._delete_memory(input_data, context)
        elif operation == "summarize":
            return await self._summarize_memory(input_data, context)
        else:
            return {"error": f"Unknown memory operation: {operation}"}
    
    async def _store_memory(self, input_data: Dict[str, Any],
                           context: WorkflowContext) -> Dict[str, Any]:
        """Store content in memory."""
        content = input_data.get("content", "")
        metadata = input_data.get("metadata", {})
        category = input_data.get("category", "general")
        
        if not content:
            return {"error": "No content provided", "success": False}
        
        # Add workflow context to metadata
        full_metadata = {
            "workflow_id": context.workflow_id,
            "category": category,
            "phase": context.current_phase,
            "timestamp": datetime.now().isoformat(),
            **metadata
        }
        
        # Store in vector memory
        entry_id = vector_memory.store(content, full_metadata)
        
        # Also store in context for quick access
        if category not in context.intermediate_results:
            context.intermediate_results[category] = []
        context.intermediate_results[category].append({
            "id": entry_id,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
        
        return {
            "success": True,
            "entry_id": entry_id,
            "category": category,
            "content_preview": content[:100] + "..." if len(content) > 100 else content
        }
    
    async def _retrieve_memory(self, input_data: Dict[str, Any],
                              context: WorkflowContext) -> Dict[str, Any]:
        """Retrieve specific memory by ID or query."""
        entry_id = input_data.get("entry_id")
        query = input_data.get("query")
        n_results = input_data.get("n_results", 5)
        
        results = []
        
        if entry_id:
            # Retrieve by ID
            entry = vector_memory.retrieve_by_id(entry_id)
            if entry:
                results = [{
                    "id": entry.id,
                    "content": entry.content,
                    "metadata": entry.metadata,
                    "similarity_score": 1.0
                }]
        elif query:
            # Search by query
            search_results = vector_memory.semantic_search(
                query, 
                context.workflow_id, 
                n_results
            )
            results = search_results
        
        return {
            "success": True,
            "results": results,
            "count": len(results)
        }
    
    async def _search_memory(self, input_data: Dict[str, Any],
                            context: WorkflowContext) -> Dict[str, Any]:
        """Search memory with filters."""
        query = input_data.get("query", "")
        category = input_data.get("category")
        n_results = input_data.get("n_results", 10)
        
        # Build filter
        filter_metadata = {"workflow_id": context.workflow_id}
        if category:
            filter_metadata["category"] = category
        
        results = vector_memory.retrieve(
            query,
            n_results,
            filter_metadata
        )
        
        return {
            "success": True,
            "query": query,
            "filters": filter_metadata,
            "results": results,
            "count": len(results)
        }
    
    async def _update_memory(self, input_data: Dict[str, Any],
                            context: WorkflowContext) -> Dict[str, Any]:
        """Update existing memory entry."""
        entry_id = input_data.get("entry_id")
        new_content = input_data.get("content")
        new_metadata = input_data.get("metadata")
        
        if not entry_id:
            return {"error": "No entry_id provided", "success": False}
        
        success = vector_memory.update(entry_id, new_content, new_metadata)
        
        return {
            "success": success,
            "entry_id": entry_id
        }
    
    async def _delete_memory(self, input_data: Dict[str, Any],
                            context: WorkflowContext) -> Dict[str, Any]:
        """Delete memory entry."""
        entry_id = input_data.get("entry_id")
        
        if not entry_id:
            return {"error": "No entry_id provided", "success": False}
        
        success = vector_memory.delete(entry_id)
        
        return {
            "success": success,
            "entry_id": entry_id
        }
    
    async def _summarize_memory(self, input_data: Dict[str, Any],
                               context: WorkflowContext) -> Dict[str, Any]:
        """Summarize memory contents for the current workflow."""
        # Get all memories for this workflow
        all_memories = vector_memory.retrieve_workflow_context(
            context.workflow_id,
            n_results=50
        )
        
        if not all_memories:
            return {
                "success": True,
                "summary": "No memories found for this workflow.",
                "memory_count": 0
            }
        
        # Create summary
        prompt = f"""Summarize the following memory entries from a business intelligence workflow:

Memory Entries:
{json.dumps([{'content': m['content'][:200], 'category': m.get('metadata', {}).get('category', 'unknown')} for m in all_memories], indent=2)}

Provide a concise summary covering:
1. Key business context
2. Main findings and insights
3. Decisions made
4. Current state of the workflow

Format as JSON with keys: business_context, key_findings, decisions_made, current_state, memory_stats"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            summary = json.loads(response["content"])
        except Exception as e:
            summary = {
                "business_context": "Workflow in progress",
                "key_findings": [],
                "decisions_made": [],
                "current_state": context.current_phase,
                "memory_stats": {
                    "total_entries": len(all_memories),
                    "categories": list(set(m.get('metadata', {}).get('category', 'unknown') for m in all_memories))
                }
            }
        
        # Add stats
        summary["memory_count"] = len(all_memories)
        summary["categories"] = list(set(
            m.get('metadata', {}).get('category', 'unknown') 
            for m in all_memories
        ))
        
        return summary
    
    async def store_conversation(self, workflow_id: str, agent: str,
                                content: str, metadata: Dict[str, Any] = None) -> str:
        """
        Store a conversation turn.
        
        Args:
            workflow_id: Workflow ID
            agent: Agent name
            content: Conversation content
            metadata: Additional metadata
            
        Returns:
            Entry ID
        """
        return vector_memory.store_conversation_turn(
            workflow_id, agent, content, metadata
        )
    
    async def get_workflow_context(self, workflow_id: str,
                                  n_results: int = 20) -> List[Dict[str, Any]]:
        """
        Retrieve full context for a workflow.
        
        Args:
            workflow_id: Workflow ID
            n_results: Number of results
            
        Returns:
            List of memory entries
        """
        return vector_memory.retrieve_workflow_context(workflow_id, n_results)
    
    async def find_similar(self, content: str, workflow_id: str = None,
                          n_results: int = 5) -> List[Dict[str, Any]]:
        """
        Find similar content in memory.
        
        Args:
            content: Content to find similar entries for
            workflow_id: Optional workflow filter
            n_results: Number of results
            
        Returns:
            List of similar entries
        """
        return vector_memory.semantic_search(content, workflow_id, n_results)
    
    async def get_memory_stats(self) -> Dict[str, Any]:
        """
        Get memory system statistics.
        
        Returns:
            Statistics dictionary
        """
        return vector_memory.get_stats()
    
    async def cleanup_old_memories(self, days_old: int = 30) -> Dict[str, Any]:
        """
        Clean up old memories (implementation would need date filtering).
        
        Args:
            days_old: Age threshold in days
            
        Returns:
            Cleanup results
        """
        # Note: This would require implementing date-based filtering in the vector DB
        # For now, this is a placeholder
        return {
            "success": True,
            "message": "Memory cleanup not yet implemented - requires date-based filtering",
            "days_threshold": days_old
        }
    
    async def export_workflow_memory(self, workflow_id: str) -> Dict[str, Any]:
        """
        Export all memory for a workflow.
        
        Args:
            workflow_id: Workflow ID
            
        Returns:
            Exported memory data
        """
        memories = await self.get_workflow_context(workflow_id)
        
        export_data = {
            "workflow_id": workflow_id,
            "exported_at": datetime.now().isoformat(),
            "memory_count": len(memories),
            "memories": memories
        }
        
        return export_data