"""
Data models and schemas for the Multi-Agent Business Intelligence Platform.
"""
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any, Literal
from datetime import datetime
from enum import Enum


class AgentType(str, Enum):
    """Types of agents in the system."""
    ORCHESTRATOR = "orchestrator"
    RESEARCH = "research"
    STRATEGY = "strategy"
    CRITIC = "critic"
    PLANNER = "planner"
    MEMORY = "memory"
    QA = "qa"


class TaskStatus(str, Enum):
    """Status of a task."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WorkflowStatus(str, Enum):
    """Status of a workflow."""
    INITIATED = "initiated"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class BusinessInput(BaseModel):
    """Input from user describing their business scenario."""
    company_description: str = Field(..., description="Description of the company")
    product_details: str = Field(..., description="Details about the product or service")
    target_audience: str = Field(..., description="Description of target audience")
    goals: List[str] = Field(..., description="List of business goals")
    constraints: Optional[List[str]] = Field(default=[], description="List of constraints")
    budget: Optional[str] = Field(default=None, description="Budget information")
    timeline: Optional[str] = Field(default=None, description="Timeline information")


class AgentMessage(BaseModel):
    """Message passed between agents."""
    sender: str = Field(..., description="Name of the sending agent")
    recipient: str = Field(..., description="Name of the receiving agent")
    content: str = Field(..., description="Message content")
    metadata: Optional[Dict[str, Any]] = Field(default={}, description="Additional metadata")
    timestamp: datetime = Field(default_factory=datetime.now)


class AgentState(BaseModel):
    """State of an individual agent."""
    agent_id: str
    agent_type: AgentType
    status: TaskStatus = TaskStatus.PENDING
    current_task: Optional[str] = None
    last_update: datetime = Field(default_factory=datetime.now)
    metrics: Dict[str, Any] = Field(default_factory=dict)


class WorkflowContext(BaseModel):
    """Context maintained throughout a workflow execution."""
    workflow_id: str
    user_input: BusinessInput
    current_phase: str = "initialization"
    agent_states: Dict[str, AgentState] = Field(default_factory=dict)
    conversation_history: List[AgentMessage] = Field(default_factory=list)
    intermediate_results: Dict[str, Any] = Field(default_factory=dict)
    final_output: Optional[Dict[str, Any]] = None
    status: WorkflowStatus = WorkflowStatus.INITIATED
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    cost_tracking: Dict[str, float] = Field(default_factory=dict)
    token_usage: Dict[str, int] = Field(default_factory=dict)


class ResearchResult(BaseModel):
    """Result from research agent."""
    query: str
    findings: List[str]
    sources: List[Dict[str, str]]
    confidence_score: float = Field(ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=datetime.now)


class StrategicRecommendation(BaseModel):
    """Strategic recommendation from strategy agent."""
    category: str
    recommendation: str
    rationale: str
    priority: int = Field(ge=1, le=5, description="1=highest priority, 5=lowest")
    expected_impact: str
    confidence: float = Field(ge=0.0, le=1.0)


class CritiqueReport(BaseModel):
    """Critique report from critic agent."""
    item_reviewed: str
    issues_found: List[Dict[str, str]]
    suggestions: List[str]
    overall_score: float = Field(ge=0.0, le=10.0)
    hallucination_risk: str = Field(..., description="low/medium/high")
    logic_gaps: List[str]
    weak_reasoning: List[str]


class ExecutionPlan(BaseModel):
    """Execution plan from planner agent."""
    objective: str
    tasks: List[Dict[str, Any]]
    timeline: Dict[str, str]
    resources_required: List[str]
    milestones: List[Dict[str, Any]]
    dependencies: List[Dict[str, str]]
    risks: List[Dict[str, str]]


class QAValidation(BaseModel):
    """QA validation result."""
    item_validated: str
    is_complete: bool
    is_well_structured: bool
    missing_elements: List[str]
    suggestions: List[str]
    passed: bool
    score: float = Field(ge=0.0, le=100.0)


class MemoryEntry(BaseModel):
    """Entry in the memory system."""
    id: str
    content: str
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)
    accessed_at: Optional[datetime] = None
    access_count: int = 0


class WorkflowEvent(BaseModel):
    """Event in the workflow execution."""
    event_type: str
    agent_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)
    data: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class AgentLog(BaseModel):
    """Log entry for agent execution."""
    agent_id: str
    action: str
    input_data: Optional[Dict[str, Any]] = None
    output_data: Optional[Dict[str, Any]] = None
    tokens_used: Dict[str, int] = Field(default_factory=dict)
    cost: float = 0.0
    duration_ms: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.now)
    success: bool = True
    error: Optional[str] = None


class FinalReport(BaseModel):
    """Final comprehensive report generated by the system."""
    executive_summary: str
    company_analysis: Dict[str, Any]
    market_research: ResearchResult
    strategic_recommendations: List[StrategicRecommendation]
    execution_plan: ExecutionPlan
    competitor_analysis: Optional[Dict[str, Any]] = None
    pricing_strategy: Optional[Dict[str, Any]] = None
    content_plan: Optional[Dict[str, Any]] = None
    growth_experiments: Optional[List[Dict[str, Any]]] = None
    risk_assessment: List[Dict[str, str]]
    success_metrics: List[Dict[str, Any]]
    critique_summary: Optional[CritiqueReport] = None
    qa_validation: Optional[QAValidation] = None
    generated_at: datetime = Field(default_factory=datetime.now)


class StreamingResponse(BaseModel):
    """Streaming response for real-time updates."""
    workflow_id: str
    event_type: str
    agent_id: Optional[str] = None
    content: Optional[str] = None
    data: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=datetime.now)


class GuardrailVerdict(BaseModel):
    """Structured verdict from input/SQL guardrail checks."""
    allowed: bool
    reason: Optional[str] = None
    risk_category: Optional[str] = None
    matched_patterns: List[str] = Field(default_factory=list)


class RouterDecision(BaseModel):
    """Structured dynamic LLM routing decision."""
    selected_tier: Literal["small", "medium", "large", "claude"]
    model_id: str
    provider: str
    reason: str
    fallback_used: bool = False


class QueryBusinessMetricsInput(BaseModel):
    """Validated input schema for MCP query_business_metrics tool."""
    sql: str = Field(..., min_length=1, max_length=4000, description="Read-only SELECT/WITH SQL query")
    max_rows: int = Field(default=50, ge=1, le=200, description="Maximum rows returned")


class QueryBusinessMetricsOutput(BaseModel):
    """Structured output schema for MCP query_business_metrics tool."""
    success: bool
    columns: List[str] = Field(default_factory=list)
    rows: List[Dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_ms: float = 0.0
    sanitized_sql: Optional[str] = None
    error: Optional[str] = None


class RetrieveBIContextInput(BaseModel):
    """Validated input schema for MCP retrieve_bi_context tool."""
    query: str = Field(..., min_length=1, max_length=2000, description="Semantic/lexical BI search query")
    top_k: int = Field(default=5, ge=1, le=25, description="Number of documents to return")
    workflow_id: Optional[str] = Field(default=None, description="Optional workflow filter")
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    use_reranker: Optional[bool] = None


class RetrievedChunk(BaseModel):
    """Single retrieved context chunk with fusion and reranking scores."""
    id: str
    content: str
    score: float = 0.0
    similarity_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    retrieval_method: str = "hybrid_rrf"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrieveBIContextOutput(BaseModel):
    """Structured output schema for MCP retrieve_bi_context tool."""
    success: bool
    query: str
    mode: str = "hybrid"
    reranker_applied: bool = False
    latency_ms: float = 0.0
    results: List[RetrievedChunk] = Field(default_factory=list)
    error: Optional[str] = None


class AgentStructuredResponse(BaseModel):
    """Structured Pydantic response returned by orchestrator BI queries."""
    query: str
    status: Literal["completed", "blocked", "error"]
    summary: str
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    tool_calls_used: List[str] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)
    metrics_data: Optional[QueryBusinessMetricsOutput] = None
    retrieved_context: List[RetrievedChunk] = Field(default_factory=list)
    router_decision: Optional[RouterDecision] = None
    guardrail_verdict: GuardrailVerdict
    trace_id: Optional[str] = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0