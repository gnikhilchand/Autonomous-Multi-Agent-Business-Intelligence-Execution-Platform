"""
FastAPI Backend for the Autonomous Multi-Agent Business Intelligence Platform.
Provides REST APIs for workflow management, streaming, and monitoring.
"""
import os
import json
import logging
import asyncio
from typing import Dict, List, Optional, Any
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import uvicorn

from config.settings import settings
from src.models import AgentStructuredResponse, BusinessInput, WorkflowStatus
from src.orchestrator import orchestrator, AgentOrchestrator
from src.llm_router import llm_router
from src.memory import vector_memory
from src.observability import tracer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Connection manager for WebSocket streaming
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, List[WebSocket]] = {}
    
    async def connect(self, websocket: WebSocket, workflow_id: str):
        await websocket.accept()
        if workflow_id not in self.active_connections:
            self.active_connections[workflow_id] = []
        self.active_connections[workflow_id].append(websocket)
    
    def disconnect(self, websocket: WebSocket, workflow_id: str):
        if workflow_id in self.active_connections:
            if websocket in self.active_connections[workflow_id]:
                self.active_connections[workflow_id].remove(websocket)
    
    async def broadcast(self, workflow_id: str, message: dict):
        if workflow_id in self.active_connections:
            for connection in self.active_connections[workflow_id]:
                try:
                    await connection.send_json(message)
                except Exception as e:
                    logger.warning(f"Failed to send message: {e}")
    
    async def send_personal(self, message: dict, websocket: WebSocket):
        try:
            await websocket.send_json(message)
        except Exception as e:
            logger.warning(f"Failed to send personal message: {e}")

manager = ConnectionManager()

# Request/Response models
class BusinessInputRequest(BaseModel):
    company_description: str
    product_details: str
    target_audience: str
    goals: List[str]
    constraints: Optional[List[str]] = []
    budget: Optional[str] = None
    timeline: Optional[str] = None

class BIQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    sql: Optional[str] = None
    workflow_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=25)
    use_reranker: Optional[bool] = None
    mock_mode: bool = False

class WorkflowResponse(BaseModel):
    workflow_id: str
    status: str
    message: str

class StatusResponse(BaseModel):
    workflow_id: str
    status: str
    current_phase: str
    progress: float
    agent_states: Dict[str, Any]
    results_available: List[str]
    created_at: str
    updated_at: str

# Lifespan context manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting Business Intelligence Platform API...")
    settings.validate()
    
    # Set up event callbacks for real-time updates
    def workflow_event_handler(event):
        asyncio.create_task(
            manager.broadcast(event.data.get("workflow_id", ""), event.model_dump())
        )
    
    orchestrator.on_event(workflow_event_handler)
    
    yield
    
    # Shutdown
    logger.info("Shutting down Business Intelligence Platform API...")

# Initialize FastAPI app
app = FastAPI(
    title="Autonomous Multi-Agent Business Intelligence Platform",
    description="AI-powered business intelligence and strategic planning platform",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.SECURITY["allowed_domains"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer(auto_error=False)

async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify authentication token."""
    # In production, implement proper JWT validation
    if credentials and credentials.credentials != settings.SECURITY["jwt_secret_key"]:
        raise HTTPException(status_code=401, detail="Invalid authentication credentials")
    return credentials


# API Routes
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Autonomous Multi-Agent Business Intelligence Platform",
        "version": "2.0.0",
        "status": "running",
        "endpoints": {
            "start_workflow": "POST /api/v1/workflows",
            "bi_query": "POST /api/v1/bi/query",
            "get_status": "GET /api/v1/workflows/{workflow_id}",
            "get_result": "GET /api/v1/workflows/{workflow_id}/result",
            "list_workflows": "GET /api/v1/workflows",
            "cancel_workflow": "DELETE /api/v1/workflows/{workflow_id}",
            "websocket": "WS /ws/{workflow_id}",
            "metrics": "GET /api/v1/metrics",
            "observability_health": "GET /health/observability",
            "memory_stats": "GET /api/v1/memory/stats"
        }
    }

@app.post("/api/v1/bi/query", response_model=AgentStructuredResponse)
async def execute_bi_query(request: BIQueryRequest):
    """Execute a guarded, MCP-powered BI query with end-to-end observability tracing."""
    return await orchestrator.execute_bi_query(
        query=request.query,
        sql=request.sql,
        workflow_id=request.workflow_id,
        top_k=request.top_k,
        use_reranker=request.use_reranker,
        mock_mode=request.mock_mode,
    )

@app.post("/api/v1/workflows", response_model=WorkflowResponse)
async def start_workflow(request: BusinessInputRequest):
    """
    Start a new business intelligence workflow.
    
    This endpoint accepts business input and initiates the multi-agent
    workflow to generate comprehensive strategic analysis.
    """
    try:
        # Convert request to BusinessInput model
        business_input = BusinessInput(
            company_description=request.company_description,
            product_details=request.product_details,
            target_audience=request.target_audience,
            goals=request.goals,
            constraints=request.constraints,
            budget=request.budget,
            timeline=request.timeline
        )
        
        # Start workflow
        workflow_id = await orchestrator.start_workflow(business_input)
        
        logger.info(f"Started workflow: {workflow_id}")
        
        return WorkflowResponse(
            workflow_id=workflow_id,
            status="initiated",
            message="Workflow started successfully. Use the workflow_id to check status."
        )
    
    except ValueError as e:
        logger.warning(f"Workflow input blocked: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to start workflow: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/workflows", response_model=List[Dict[str, Any]])
async def list_workflows():
    """List all active workflows."""
    return orchestrator.list_active_workflows()

@app.get("/api/v1/workflows/{workflow_id}", response_model=StatusResponse)
async def get_workflow_status(workflow_id: str):
    """Get the current status of a workflow."""
    status = orchestrator.get_workflow_status(workflow_id)
    
    if "error" in status:
        raise HTTPException(status_code=404, detail=status["error"])
    
    return StatusResponse(**status)

@app.get("/api/v1/workflows/{workflow_id}/result")
async def get_workflow_result(workflow_id: str):
    """Get the final result of a completed workflow."""
    result = await orchestrator.get_workflow_result(workflow_id)
    
    if result is None:
        status = orchestrator.get_workflow_status(workflow_id)
        if "error" in status:
            raise HTTPException(status_code=404, detail=status["error"])
        else:
            raise HTTPException(
                status_code=400, 
                detail=f"Workflow not yet completed. Current status: {status['status']}"
            )
    
    return result

@app.delete("/api/v1/workflows/{workflow_id}")
async def cancel_workflow(workflow_id: str):
    """Cancel a running workflow."""
    success = await orchestrator.cancel_workflow(workflow_id)
    
    if not success:
        raise HTTPException(status_code=400, detail="Could not cancel workflow")
    
    return {"message": "Workflow cancelled successfully", "workflow_id": workflow_id}

@app.websocket("/ws/{workflow_id}")
async def websocket_endpoint(websocket: WebSocket, workflow_id: str):
    """WebSocket endpoint for real-time workflow updates."""
    await manager.connect(websocket, workflow_id)
    
    try:
        # Send current status immediately
        status = orchestrator.get_workflow_status(workflow_id)
        if "error" not in status:
            await manager.send_personal({
                "type": "status_update",
                "data": status
            }, websocket)
        
        # Keep connection alive
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                # Handle incoming messages if needed
            except asyncio.TimeoutError:
                # Send heartbeat
                await manager.send_personal({
                    "type": "heartbeat",
                    "timestamp": datetime.now().isoformat()
                }, websocket)
    except WebSocketDisconnect:
        manager.disconnect(websocket, workflow_id)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket, workflow_id)

@app.get("/api/v1/metrics")
async def get_metrics():
    """Get system metrics including agent performance, costs, and observability stats."""
    agent_metrics = orchestrator.get_agent_metrics()
    cost_report = llm_router.get_cost_report()
    observability_summary = tracer.get_summary()
    
    return {
        "agent_metrics": agent_metrics,
        "cost_report": cost_report,
        "observability": observability_summary,
        "active_workflows": len(orchestrator.list_active_workflows()),
        "total_workflows": len(orchestrator.active_workflows),
        "memory_stats": vector_memory.get_stats(),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health/observability")
@app.get("/api/v1/health/observability")
async def get_observability_health():
    """Return runtime observability summary (p50/p95 latency, routing distribution, guardrail blocks)."""
    summary = tracer.get_summary()
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        **summary,
    }

@app.get("/api/v1/memory/stats")
async def get_memory_stats():
    """Get vector memory statistics."""
    return vector_memory.get_stats()

@app.get("/api/v1/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "components": {
            "api": "running",
            "orchestrator": "running",
            "memory": "running",
            "llm_router": "running",
            "mcp_tools": "running",
            "observability": "running",
        }
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return {"detail": "Resource not found"}, 404

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return {"detail": "Internal server error"}, 500


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )