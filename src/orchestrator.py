"""
Agent Orchestration Engine - Controls workflow and delegation between agents.
Uses a LangGraph-inspired state machine approach for workflow management.
"""
import uuid
import json
import asyncio
import logging
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime
from enum import Enum

from config.settings import settings
from src.models import (
    BusinessInput, WorkflowContext, WorkflowStatus, TaskStatus,
    AgentType, AgentState, WorkflowEvent, FinalReport
)
from src.agents import (
    OrchestratorAgent, ResearchAgent, StrategyAgent, 
    CriticAgent, PlannerAgent, MemoryAgent, QAAgent
)
from src.memory import vector_memory
from src.llm_router import llm_router


logger = logging.getLogger(__name__)


class WorkflowPhase(str, Enum):
    """Workflow phases."""
    INITIALIZATION = "initialization"
    RESEARCH = "research"
    ANALYSIS = "analysis"
    STRATEGY = "strategy"
    CRITIQUE = "critique"
    PLANNING = "planning"
    VALIDATION = "validation"
    FINALIZATION = "finalization"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentOrchestrator:
    """
    Main orchestration engine that coordinates all agents
    and manages the workflow execution.
    """
    
    def __init__(self):
        # Initialize all agents
        self.agents = {
            "orchestrator": OrchestratorAgent(),
            "research": ResearchAgent(),
            "strategy": StrategyAgent(),
            "critic": CriticAgent(),
            "planner": PlannerAgent(),
            "memory": MemoryAgent(),
            "qa": QAAgent()
        }
        
        # Workflow registry
        self.active_workflows: Dict[str, WorkflowContext] = {}
        
        # Event callbacks
        self._event_callbacks: List[Callable] = []
        
        # Cost and rate limiting
        self._cost_limit = settings.SECURITY["cost_limit_per_session"]
        self._max_iterations = settings.SECURITY["max_agent_iterations"]
        
        logger.info("Agent Orchestrator initialized")
    
    def on_event(self, callback: Callable[[WorkflowEvent], None]):
        """Register an event callback."""
        self._event_callbacks.append(callback)
    
    def _emit_event(self, event: WorkflowEvent):
        """Emit an event to all callbacks."""
        for callback in self._event_callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.warning(f"Event callback error: {e}")
    
    async def start_workflow(self, business_input: BusinessInput) -> str:
        """
        Start a new workflow with the given business input.
        
        Args:
            business_input: User's business input
            
        Returns:
            Workflow ID
        """
        workflow_id = str(uuid.uuid4())
        
        # Create workflow context
        context = WorkflowContext(
            workflow_id=workflow_id,
            user_input=business_input,
            status=WorkflowStatus.RUNNING,
            current_phase=WorkflowPhase.INITIALIZATION
        )
        
        # Initialize agent states
        for agent_name, agent in self.agents.items():
            context.agent_states[agent_name] = AgentState(
                agent_id=agent.agent_id,
                agent_type=agent.agent_type,
                status=TaskStatus.PENDING
            )
        
        # Store workflow
        self.active_workflows[workflow_id] = context
        
        # Store business input to memory
        vector_memory.store_business_input(business_input, workflow_id)
        
        # Emit start event
        self._emit_event(WorkflowEvent(
            event_type="workflow_started",
            data={"workflow_id": workflow_id}
        ))
        
        # Start workflow execution in background
        asyncio.create_task(self._execute_workflow(workflow_id))
        
        return workflow_id
    
    async def _execute_workflow(self, workflow_id: str):
        """Execute the full workflow."""
        context = self.active_workflows.get(workflow_id)
        if not context:
            logger.error(f"Workflow {workflow_id} not found")
            return
        
        try:
            # Phase 1: Initialization & Input Analysis
            context.current_phase = WorkflowPhase.INITIALIZATION
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.INITIALIZATION, "workflow_id": workflow_id}
            ))
            
            analysis = await self.agents["orchestrator"].execute(
                {"action": "analyze"}, context
            )
            context.intermediate_results["input_analysis"] = analysis
            
            # Phase 2: Research
            context.current_phase = WorkflowPhase.RESEARCH
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.RESEARCH, "workflow_id": workflow_id}
            ))
            
            research_result = await self.agents["research"].execute(
                {"focus_areas": analysis.get("focus_areas", [])}, context
            )
            context.intermediate_results["research_findings"] = research_result
            
            # Phase 3: Strategy Development
            context.current_phase = WorkflowPhase.STRATEGY
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.STRATEGY, "workflow_id": workflow_id}
            ))
            
            strategy_result = await self.agents["strategy"].execute(
                {}, context
            )
            context.intermediate_results["strategy_recommendations"] = strategy_result
            
            # Phase 4: Critique & Review
            context.current_phase = WorkflowPhase.CRITIQUE
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.CRITIQUE, "workflow_id": workflow_id}
            ))
            
            critique_result = await self.agents["critic"].execute(
                {"item_to_review": "strategy"}, context
            )
            context.intermediate_results["critique_report"] = critique_result
            
            # Check if iteration is needed
            if critique_result.get("overall_score", 0) < 6:
                logger.info("Strategy score below threshold, iterating...")
                # Improve strategy based on critique
                improved_strategy = await self._improve_strategy(
                    context, critique_result
                )
                context.intermediate_results["strategy_recommendations"] = improved_strategy
                
                # Re-critique
                critique_result = await self.agents["critic"].execute(
                    {"item_to_review": "strategy"}, context
                )
                context.intermediate_results["critique_report"] = critique_result
            
            # Phase 5: Execution Planning
            context.current_phase = WorkflowPhase.PLANNING
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.PLANNING, "workflow_id": workflow_id}
            ))
            
            execution_plan = await self.agents["planner"].execute({}, context)
            context.intermediate_results["execution_plan"] = execution_plan
            
            # Phase 6: QA Validation
            context.current_phase = WorkflowPhase.VALIDATION
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.VALIDATION, "workflow_id": workflow_id}
            ))
            
            qa_result = await self.agents["qa"].execute(
                {"item_to_validate": "final_report"}, context
            )
            context.intermediate_results["qa_validation"] = qa_result
            
            # Phase 7: Finalization
            context.current_phase = WorkflowPhase.FINALIZATION
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.FINALIZATION, "workflow_id": workflow_id}
            ))
            
            # Generate final report
            final_report = await self._generate_final_report(context)
            context.final_output = final_report
            
            # Mark as completed
            context.status = WorkflowStatus.COMPLETED
            context.updated_at = datetime.now()
            
            self._emit_event(WorkflowEvent(
                event_type="workflow_completed",
                data={
                    "workflow_id": workflow_id,
                    "final_report": final_report
                }
            ))
            
            logger.info(f"Workflow {workflow_id} completed successfully")
            
        except Exception as e:
            logger.error(f"Workflow {workflow_id} failed: {str(e)}")
            context.status = WorkflowStatus.FAILED
            context.updated_at = datetime.now()
            
            self._emit_event(WorkflowEvent(
                event_type="workflow_failed",
                data={"workflow_id": workflow_id, "error": str(e)}
            ))
    
    async def _improve_strategy(self, context: WorkflowContext,
                               critique: Dict[str, Any]) -> Dict[str, Any]:
        """Improve strategy based on critique feedback."""
        current_strategy = context.intermediate_results.get("strategy_recommendations", {})
        
        prompt = f"""Improve the following strategy based on the critique:

CURRENT STRATEGY:
{json.dumps(current_strategy, indent=2)}

CRITIQUE:
{json.dumps(critique, indent=2)}

Please revise the strategy to address all issues identified in the critique,
especially:
- Factual accuracy issues
- Logical gaps
- Completeness gaps
- Feasibility concerns

Provide the improved strategy in the same format."""
        
        response = await self.agents["strategy"].process(prompt, json_mode=True)
        
        try:
            return json.loads(response["content"])
        except json.JSONDecodeError:
            return current_strategy
    
    async def _generate_final_report(self, context: WorkflowContext) -> Dict[str, Any]:
        """Generate the final comprehensive report."""
        # Synthesize all results
        synthesis = await self.agents["orchestrator"].execute(
            {"action": "synthesize"}, context
        )
        
        # Build final report
        final_report = {
            "workflow_id": context.workflow_id,
            "generated_at": datetime.now().isoformat(),
            "executive_summary": synthesis.get("synthesized_report", {}).get("executive_summary", ""),
            "company_analysis": context.intermediate_results.get("input_analysis", {}),
            "market_research": context.intermediate_results.get("research_findings", {}),
            "strategic_recommendations": context.intermediate_results.get("strategy_recommendations", {}),
            "critique_summary": context.intermediate_results.get("critique_report", {}),
            "execution_plan": context.intermediate_results.get("execution_plan", {}),
            "qa_validation": context.intermediate_results.get("qa_validation", {}),
            "synthesized_report": synthesis.get("synthesized_report", {}),
            "cost_tracking": llm_router.get_cost_report(),
            "workflow_metadata": {
                "duration_seconds": (datetime.now() - context.created_at).total_seconds(),
                "phases_completed": [
                    WorkflowPhase.INITIALIZATION,
                    WorkflowPhase.RESEARCH,
                    WorkflowPhase.STRATEGY,
                    WorkflowPhase.CRITIQUE,
                    WorkflowPhase.PLANNING,
                    WorkflowPhase.VALIDATION,
                    WorkflowPhase.FINALIZATION
                ]
            }
        }
        
        return final_report
    
    def get_workflow_status(self, workflow_id: str) -> Dict[str, Any]:
        """Get current status of a workflow."""
        context = self.active_workflows.get(workflow_id)
        if not context:
            return {"error": "Workflow not found"}
        
        return {
            "workflow_id": context.workflow_id,
            "status": context.status.value,
            "current_phase": context.current_phase,
            "progress": self._calculate_progress(context),
            "agent_states": {
                agent_id: {
                    "status": state.status.value,
                    "last_update": state.last_update.isoformat()
                }
                for agent_id, state in context.agent_states.items()
            },
            "results_available": list(context.intermediate_results.keys()),
            "created_at": context.created_at.isoformat(),
            "updated_at": context.updated_at.isoformat()
        }
    
    def _calculate_progress(self, context: WorkflowContext) -> float:
        """Calculate workflow progress percentage."""
        phase_weights = {
            WorkflowPhase.INITIALIZATION: 0.05,
            WorkflowPhase.RESEARCH: 0.20,
            WorkflowPhase.ANALYSIS: 0.05,
            WorkflowPhase.STRATEGY: 0.25,
            WorkflowPhase.CRITIQUE: 0.10,
            WorkflowPhase.PLANNING: 0.20,
            WorkflowPhase.VALIDATION: 0.10,
            WorkflowPhase.FINALIZATION: 0.05
        }
        
        progress = 0.0
        current_phase = context.current_phase
        
        for phase, weight in phase_weights.items():
            if phase == current_phase:
                progress += weight * 0.5  # Half weight for current phase
                break
            elif self._phase_completed(phase, context):
                progress += weight
        
        return min(progress, 1.0)
    
    def _phase_completed(self, phase: WorkflowPhase, context: WorkflowContext) -> bool:
        """Check if a phase is completed."""
        phase_results = {
            WorkflowPhase.INITIALIZATION: "input_analysis",
            WorkflowPhase.RESEARCH: "research_findings",
            WorkflowPhase.STRATEGY: "strategy_recommendations",
            WorkflowPhase.CRITIQUE: "critique_report",
            WorkflowPhase.PLANNING: "execution_plan",
            WorkflowPhase.VALIDATION: "qa_validation",
            WorkflowPhase.FINALIZATION: "final_output"
        }
        
        result_key = phase_results.get(phase)
        if not result_key:
            return False
        
        return result_key in context.intermediate_results
    
    async def get_workflow_result(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get the final result of a completed workflow."""
        context = self.active_workflows.get(workflow_id)
        if not context:
            return None
        
        if context.status != WorkflowStatus.COMPLETED:
            return None
        
        return context.final_output
    
    def list_active_workflows(self) -> List[Dict[str, Any]]:
        """List all active workflows."""
        return [
            {
                "workflow_id": wf_id,
                "status": context.status.value,
                "current_phase": context.current_phase,
                "created_at": context.created_at.isoformat()
            }
            for wf_id, context in self.active_workflows.items()
            if context.status in [WorkflowStatus.RUNNING, WorkflowStatus.PAUSED]
        ]
    
    async def cancel_workflow(self, workflow_id: str) -> bool:
        """Cancel a running workflow."""
        context = self.active_workflows.get(workflow_id)
        if not context:
            return False
        
        if context.status in [WorkflowStatus.COMPLETED, WorkflowStatus.FAILED, WorkflowStatus.CANCELLED]:
            return False
        
        context.status = WorkflowStatus.CANCELLED
        context.updated_at = datetime.now()
        
        self._emit_event(WorkflowEvent(
            event_type="workflow_cancelled",
            data={"workflow_id": workflow_id}
        ))
        
        return True
    
    def get_agent_metrics(self) -> Dict[str, Any]:
        """Get metrics from all agents."""
        metrics = {}
        for agent_name, agent in self.agents.items():
            metrics[agent_name] = {
                "agent_id": agent.agent_id,
                "state": agent.get_state().model_dump(),
                "metrics": agent.get_metrics(),
                "logs_count": len(agent.get_logs())
            }
        return metrics
    
    def reset(self):
        """Reset the orchestrator to initial state."""
        self.active_workflows.clear()
        for agent in self.agents.values():
            agent.reset()
        llm_router.reset_tracking()
        logger.info("Orchestrator reset to initial state")


# Global orchestrator instance
orchestrator = AgentOrchestrator()