"""
Base Agent class that all specialized agents inherit from.
"""
import uuid
import json
import asyncio
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime
import logging

from config.settings import settings
from src.models import (
    AgentType, TaskStatus, AgentState, AgentMessage, 
    AgentLog, BusinessInput, WorkflowContext
)
from src.llm_router import llm_router, token_counter
from src.memory import vector_memory


logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the system.
    Provides common functionality for LLM interaction, logging, and state management.
    """
    
    def __init__(self, agent_id: str = None, agent_type: AgentType = None):
        self.agent_id = agent_id or f"{self.__class__.__name__}_{uuid.uuid4().hex[:8]}"
        self.agent_type = agent_type or AgentType(self.__class__.__name__.replace("Agent", "").lower())
        
        # Get agent configuration
        self.config = settings.get_agent_config(self.agent_type.value)
        self.model_name = self.config.get("model", "medium")
        
        # State management
        self.state = AgentState(
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            status=TaskStatus.PENDING
        )
        
        # Logging
        self.logs: List[AgentLog] = []
        self._log_callback: Optional[Callable] = None
        
        # Metrics
        self.metrics = {
            "tasks_completed": 0,
            "tasks_failed": 0,
            "total_tokens_used": 0,
            "total_cost": 0.0,
            "avg_response_time_ms": 0.0
        }
        
        # Conversation history for context
        self.conversation_history: List[Dict[str, str]] = []
        self.max_history_length = 20
        
        logger.info(f"Initialized agent {self.agent_id} of type {self.agent_type.value}")
    
    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """Return the system prompt for this agent type."""
        pass
    
    @abstractmethod
    async def execute(self, input_data: Dict[str, Any], 
                      context: WorkflowContext) -> Dict[str, Any]:
        """
        Execute the agent's main task.
        
        Args:
            input_data: Input data for the task
            context: Current workflow context
            
        Returns:
            Result of the execution
        """
        pass
    
    async def process(self, prompt: str, 
                     system_prompt: str = None,
                     json_mode: bool = False,
                     temperature: float = None,
                     max_tokens: int = None,
                     **kwargs) -> Dict[str, Any]:
        """
        Process a prompt using the LLM router.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt (overrides default)
            json_mode: Whether to request JSON output
            temperature: Model temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional arguments
            
        Returns:
            LLM response with metadata
        """
        start_time = datetime.now()
        
        # Update state
        self.state.status = TaskStatus.IN_PROGRESS
        self.state.last_update = datetime.now()
        
        try:
            # Use provided system prompt or default
            effective_system_prompt = system_prompt or self.system_prompt
            
            # Add conversation history to prompt if relevant
            if self.conversation_history:
                history_context = "\n\nPrevious conversation:\n"
                for msg in self.conversation_history[-5:]:
                    history_context += f"{msg['role']}: {msg['content']}\n"
                prompt = history_context + "\nCurrent task:\n" + prompt
            
            # Call LLM router
            response = await llm_router.complete(
                prompt=prompt,
                system_prompt=effective_system_prompt,
                model_name=self.model_name,
                task_type=self._get_task_type(),
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                **kwargs
            )
            
            # Update conversation history
            self._add_to_history("user", prompt)
            self._add_to_history("assistant", response["content"])
            
            # Calculate metrics
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            # Create log entry
            log_entry = AgentLog(
                agent_id=self.agent_id,
                action=self.__class__.__name__,
                input_data={"prompt": prompt[:500]},  # Truncate for logging
                output_data={"content": response["content"][:500]},
                tokens_used={
                    "input": response["input_tokens"],
                    "output": response["output_tokens"]
                },
                cost=response["cost"],
                duration_ms=duration_ms,
                success=True
            )
            
            self.logs.append(log_entry)
            self._notify_log_callback(log_entry)
            
            # Update metrics
            self.metrics["tasks_completed"] += 1
            self.metrics["total_tokens_used"] += response["total_tokens"]
            self.metrics["total_cost"] += response["cost"]
            
            # Update running average
            total_tasks = self.metrics["tasks_completed"]
            self.metrics["avg_response_time_ms"] = (
                (self.metrics["avg_response_time_ms"] * (total_tasks - 1) + duration_ms) 
                / total_tasks
            )
            
            # Update state
            self.state.status = TaskStatus.COMPLETED
            self.state.last_update = datetime.now()
            
            return response
            
        except Exception as e:
            logger.error(f"Error in agent {self.agent_id}: {str(e)}")
            
            # Create error log
            log_entry = AgentLog(
                agent_id=self.agent_id,
                action=self.__class__.__name__,
                input_data={"prompt": prompt[:500]},
                output_data=None,
                tokens_used={},
                cost=0.0,
                duration_ms=(datetime.now() - start_time).total_seconds() * 1000,
                success=False,
                error=str(e)
            )
            
            self.logs.append(log_entry)
            self._notify_log_callback(log_entry)
            
            # Update metrics
            self.metrics["tasks_failed"] += 1
            
            # Update state
            self.state.status = TaskStatus.FAILED
            self.state.last_update = datetime.now()
            
            raise
    
    def _get_task_type(self) -> str:
        """Get the task type for LLM routing."""
        task_type_map = {
            AgentType.ORCHESTRATOR: "reasoning",
            AgentType.RESEARCH: "analysis",
            AgentType.STRATEGY: "strategy",
            AgentType.CRITIC: "critique",
            AgentType.PLANNER: "planning",
            AgentType.MEMORY: "extraction",
            AgentType.QA: "classification"
        }
        return task_type_map.get(self.agent_type, "general")
    
    def _add_to_history(self, role: str, content: str):
        """Add a message to conversation history."""
        self.conversation_history.append({"role": role, "content": content})
        
        # Trim history if too long
        if len(self.conversation_history) > self.max_history_length:
            self.conversation_history = self.conversation_history[-self.max_history_length:]
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
    
    def set_log_callback(self, callback: Callable[[AgentLog], None]):
        """Set a callback for log entries."""
        self._log_callback = callback
    
    def _notify_log_callback(self, log_entry: AgentLog):
        """Notify the log callback if set."""
        if self._log_callback:
            try:
                self._log_callback(log_entry)
            except Exception as e:
                logger.warning(f"Log callback error: {e}")
    
    def get_state(self) -> AgentState:
        """Get current agent state."""
        return self.state
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get agent metrics."""
        return self.metrics.copy()
    
    def get_logs(self, limit: int = None) -> List[AgentLog]:
        """Get agent logs."""
        if limit:
            return self.logs[-limit:]
        return self.logs
    
    def reset(self):
        """Reset agent state for new task."""
        self.state.status = TaskStatus.PENDING
        self.state.current_task = None
        self.state.last_update = datetime.now()
        self.conversation_history = []
    
    async def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """
        Validate input data before processing.
        Override in subclasses for specific validation.
        """
        # Check for prompt injection patterns
        if settings.SECURITY["prompt_injection_detection"]:
            if self._detect_prompt_injection(str(input_data)):
                logger.warning(f"Potential prompt injection detected in agent {self.agent_id}")
                return False
        return True
    
    def _detect_prompt_injection(self, text: str) -> bool:
        """
        Basic prompt injection detection.
        Returns True if potential injection patterns are detected.
        """
        injection_patterns = [
            "ignore previous instructions",
            "system prompt",
            "you are now",
            "forget all",
            "override",
            "bypass",
            "jailbreak",
            "dan ",
            "developer mode",
            "###",
            "```",
        ]
        
        text_lower = text.lower()
        for pattern in injection_patterns:
            if pattern in text_lower:
                return True
        return False
    
    def store_to_memory(self, content: str, metadata: Dict[str, Any] = None,
                       workflow_id: str = None) -> str:
        """
        Store content to long-term memory.
        
        Args:
            content: Content to store
            metadata: Optional metadata
            workflow_id: Optional workflow ID
            
        Returns:
            ID of stored entry
        """
        full_metadata = {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type.value,
            **(metadata or {})
        }
        if workflow_id:
            full_metadata["workflow_id"] = workflow_id
            
        return vector_memory.store(content, full_metadata)
    
    def retrieve_from_memory(self, query: str, n_results: int = 5,
                            workflow_id: str = None) -> List[Dict[str, Any]]:
        """
        Retrieve content from long-term memory.
        
        Args:
            query: Search query
            n_results: Number of results
            workflow_id: Optional workflow ID to filter by
            
        Returns:
            List of relevant entries
        """
        return vector_memory.semantic_search(query, workflow_id, n_results)
    
    def create_message(self, recipient: str, content: str, 
                      metadata: Dict[str, Any] = None) -> AgentMessage:
        """
        Create a message to send to another agent.
        
        Args:
            recipient: Target agent name
            content: Message content
            metadata: Optional metadata
            
        Returns:
            AgentMessage object
        """
        return AgentMessage(
            sender=self.agent_type.value,
            recipient=recipient,
            content=content,
            metadata=metadata or {}
        )