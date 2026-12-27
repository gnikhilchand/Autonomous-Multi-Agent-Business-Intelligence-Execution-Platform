"""
Agent Orchestration Engine - Controls workflow and delegation between agents.
Uses a LangGraph-inspired state machine approach for workflow management.
"""
import uuid
import json
import time
import asyncio
import logging
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime
from enum import Enum

from config.settings import settings
from src.models import (
    BusinessInput, WorkflowContext, WorkflowStatus, TaskStatus,
    AgentType, AgentState, WorkflowEvent, FinalReport,
    AgentStructuredResponse, GuardrailVerdict, QueryBusinessMetricsOutput
)
from src.agents import (
    OrchestratorAgent, ResearchAgent, StrategyAgent, 
    CriticAgent, PlannerAgent, MemoryAgent, QAAgent
)
from src.memory import vector_memory
from src.llm_router import llm_router, token_counter
from src.guardrails import guardrail_engine
from src.mcp_client import MCPToolClient, mcp_client as default_mcp_client
from src.observability import tracer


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
    
    def __init__(self, mcp_client_instance: Optional[MCPToolClient] = None):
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
        
        # Standardized MCP tool client adapter
        self.mcp_client = mcp_client_instance or default_mcp_client

        # Workflow registry
        self.active_workflows: Dict[str, WorkflowContext] = {}
        
        # Event callbacks
        self._event_callbacks: List[Callable] = []
        
        # Cost and rate limiting
        self._cost_limit = settings.SECURITY["cost_limit_per_session"]
        self._max_iterations = settings.SECURITY["max_agent_iterations"]
        
        logger.info("Agent Orchestrator initialized (MCP transport=%s)", self.mcp_client.transport)
    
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
        if settings.SECURITY.get("prompt_injection_detection", True):
            combined_text = " ".join(
                [
                    business_input.company_description,
                    business_input.product_details,
                    business_input.target_audience,
                    " ".join(business_input.goals),
                    " ".join(business_input.constraints or []),
                ]
            )
            verdict = guardrail_engine.check_prompt_injection(combined_text)
            if not verdict.allowed:
                raise ValueError(verdict.reason or "Input blocked by security guardrails.")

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
            def _mark_agent(agent_key: str, status: TaskStatus) -> None:
                if agent_key in context.agent_states:
                    context.agent_states[agent_key].status = status
                    context.agent_states[agent_key].last_update = datetime.now()

            # Phase 1: Initialization & Input Analysis
            context.current_phase = WorkflowPhase.INITIALIZATION
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.INITIALIZATION, "workflow_id": workflow_id}
            ))
            _mark_agent("orchestrator", TaskStatus.IN_PROGRESS)
            analysis = await self.agents["orchestrator"].execute(
                {"action": "analyze"}, context
            )
            _mark_agent("orchestrator", TaskStatus.COMPLETED)
            context.intermediate_results["input_analysis"] = analysis
            
            # Phase 2: Research (enriched via MCP hybrid retrieval)
            context.current_phase = WorkflowPhase.RESEARCH
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.RESEARCH, "workflow_id": workflow_id}
            ))

            _mark_agent("memory", TaskStatus.IN_PROGRESS)
            try:
                mcp_ctx = await self.mcp_client.retrieve_bi_context(
                    query=f"{context.user_input.company_description} {context.user_input.product_details}",
                    top_k=5,
                    workflow_id=workflow_id,
                )
                context.intermediate_results["mcp_context"] = mcp_ctx.model_dump()
            except Exception as mcp_exc:
                logger.warning("MCP context enrichment skipped: %s", mcp_exc)
            _mark_agent("memory", TaskStatus.COMPLETED)
            
            _mark_agent("research", TaskStatus.IN_PROGRESS)
            research_result = await self.agents["research"].execute(
                {"focus_areas": analysis.get("focus_areas", [])}, context
            )
            _mark_agent("research", TaskStatus.COMPLETED)
            context.intermediate_results["research_findings"] = research_result
            
            # Phase 3: Strategy Development
            context.current_phase = WorkflowPhase.STRATEGY
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.STRATEGY, "workflow_id": workflow_id}
            ))
            
            _mark_agent("strategy", TaskStatus.IN_PROGRESS)
            strategy_result = await self.agents["strategy"].execute(
                {}, context
            )
            _mark_agent("strategy", TaskStatus.COMPLETED)
            context.intermediate_results["strategy_recommendations"] = strategy_result
            
            # Phase 4: Critique & Review
            context.current_phase = WorkflowPhase.CRITIQUE
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.CRITIQUE, "workflow_id": workflow_id}
            ))
            
            _mark_agent("critic", TaskStatus.IN_PROGRESS)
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
            _mark_agent("critic", TaskStatus.COMPLETED)
            
            # Phase 5: Execution Planning
            context.current_phase = WorkflowPhase.PLANNING
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.PLANNING, "workflow_id": workflow_id}
            ))
            
            _mark_agent("planner", TaskStatus.IN_PROGRESS)
            execution_plan = await self.agents["planner"].execute({}, context)
            _mark_agent("planner", TaskStatus.COMPLETED)
            context.intermediate_results["execution_plan"] = execution_plan
            
            # Phase 6: QA Validation
            context.current_phase = WorkflowPhase.VALIDATION
            self._emit_event(WorkflowEvent(
                event_type="phase_started",
                data={"phase": WorkflowPhase.VALIDATION, "workflow_id": workflow_id}
            ))
            
            _mark_agent("qa", TaskStatus.IN_PROGRESS)
            qa_result = await self.agents["qa"].execute(
                {"item_to_validate": "final_report"}, context
            )
            _mark_agent("qa", TaskStatus.COMPLETED)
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
            context.current_phase = WorkflowPhase.COMPLETED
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
        if context.status == WorkflowStatus.COMPLETED:
            return 1.0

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
    
    def _infer_bi_sql(self, query: str) -> Optional[str]:
        """Map natural-language BI metric questions to safe read-only SQL when applicable."""
        q = query.lower()
        if any(k in q for k in ("arr", "mrr", "revenue", "nrr", "gross margin", "churn")):
            if "region" in q:
                return (
                    "SELECT region, quarter, ROUND(SUM(arr_usd), 2) AS total_arr_usd, "
                    "ROUND(AVG(net_revenue_retention_pct), 2) AS avg_nrr_pct "
                    "FROM revenue_metrics GROUP BY region, quarter ORDER BY quarter DESC, total_arr_usd DESC"
                )
            if "segment" in q:
                return (
                    "SELECT segment, quarter, ROUND(SUM(arr_usd), 2) AS total_arr_usd, "
                    "ROUND(AVG(churn_rate_pct), 2) AS avg_churn_pct "
                    "FROM revenue_metrics GROUP BY segment, quarter ORDER BY quarter DESC, total_arr_usd DESC"
                )
            return (
                "SELECT quarter, ROUND(SUM(arr_usd), 2) AS total_arr_usd, "
                "ROUND(SUM(mrr_usd), 2) AS total_mrr_usd, "
                "ROUND(AVG(net_revenue_retention_pct), 2) AS avg_nrr_pct "
                "FROM revenue_metrics GROUP BY quarter ORDER BY quarter"
            )
        if any(k in q for k in ("cac", "ltv", "cohort", "payback")):
            return (
                "SELECT segment, ROUND(AVG(cac_usd), 2) AS avg_cac_usd, "
                "ROUND(AVG(ltv_usd), 2) AS avg_ltv_usd, "
                "ROUND(AVG(payback_months), 2) AS avg_payback_months "
                "FROM customer_cohorts GROUP BY segment ORDER BY avg_ltv_usd DESC"
            )
        if any(k in q for k in ("channel", "roas", "marketing", "pipeline", "conversion")):
            return (
                "SELECT channel, quarter, spend_usd, pipeline_usd, closed_won_usd, roas "
                "FROM channel_performance ORDER BY quarter DESC, roas DESC"
            )
        if any(k in q for k in ("kpi", "rule of 40", "magic number", "automation")):
            return (
                "SELECT metric_name, period, department, value, unit, target_value "
                "FROM bi_kpis ORDER BY metric_name"
            )
        return None

    async def execute_bi_query(
        self,
        query: str,
        sql: Optional[str] = None,
        workflow_id: Optional[str] = None,
        top_k: int = 5,
        use_reranker: Optional[bool] = None,
        mock_mode: bool = False,
    ) -> AgentStructuredResponse:
        """
        Execute a guarded, MCP-standardized BI query with dynamic routing,
        hybrid retrieval, optional SQL execution, end-to-end tracing, and
        Pydantic structured output.
        """
        start = time.perf_counter()

        with tracer.trace_request(
            "bi_query",
            attributes={"query": query[:120], "has_sql": bool(sql), "workflow_id": workflow_id or ""},
        ) as trace_rec:
            # 1. Prompt-injection & embedded SQL-injection guardrail check
            with tracer.span(trace_rec, "guardrail_check") as g_span:
                verdict = guardrail_engine.check_prompt_injection(query)
                g_span.attributes["allowed"] = verdict.allowed
                g_span.attributes["risk_category"] = verdict.risk_category

            if not verdict.allowed:
                trace_rec.attributes["blocked"] = True
                return AgentStructuredResponse(
                    query=query,
                    status="blocked",
                    summary=verdict.reason or "Request blocked by input guardrails.",
                    confidence=1.0,
                    guardrail_verdict=verdict,
                    trace_id=trace_rec.trace_id,
                    latency_ms=round((time.perf_counter() - start) * 1000, 3),
                )

            # 2. Dynamic LLM router decision
            with tracer.span(trace_rec, "dynamic_router") as r_span:
                q_tokens = token_counter.count_tokens(query)
                complexity = "complex" if (sql or len(query) > 120) else "medium"
                decision = llm_router.select_model_with_decision(
                    task_type="analysis",
                    input_length=q_tokens,
                    complexity=complexity,
                    require_structured_output=True,
                )
                tracer.record_routing(decision.selected_tier, decision.model_id)
                r_span.attributes["selected_tier"] = decision.selected_tier
                r_span.attributes["model_id"] = decision.model_id
                r_span.attributes["reason"] = decision.reason
                r_span.fallback_used = decision.fallback_used

            tool_calls_used: List[str] = []
            citations: List[str] = []

            # 3. MCP retrieve_bi_context
            with tracer.span(trace_rec, "mcp.retrieve_bi_context") as ctx_span:
                ctx_out = await self.mcp_client.retrieve_bi_context(
                    query=query,
                    top_k=top_k,
                    workflow_id=workflow_id,
                    mode="hybrid",
                    use_reranker=use_reranker,
                )
                ctx_span.attributes["results_count"] = len(ctx_out.results)
                ctx_span.attributes["mode"] = ctx_out.mode
                ctx_span.attributes["reranker_applied"] = ctx_out.reranker_applied

            tool_calls_used.append("retrieve_bi_context")
            if ctx_out.success:
                citations = [chunk.id for chunk in ctx_out.results if chunk.id]

            # 4. MCP query_business_metrics (explicit SQL or inferred read-only BI SQL)
            metrics_out: Optional[QueryBusinessMetricsOutput] = None
            effective_sql = sql or self._infer_bi_sql(query)
            if effective_sql:
                with tracer.span(trace_rec, "mcp.query_business_metrics") as sql_span:
                    metrics_out = await self.mcp_client.query_business_metrics(
                        sql=effective_sql,
                        max_rows=settings.MCP.get("max_rows", 50),
                    )
                    sql_span.attributes["success"] = metrics_out.success
                    sql_span.attributes["row_count"] = metrics_out.row_count
                    if not metrics_out.success:
                        sql_span.status = "error"
                        sql_span.error = metrics_out.error

                tool_calls_used.append("query_business_metrics")
                if not metrics_out.success and sql:
                    trace_rec.attributes["blocked"] = True
                    return AgentStructuredResponse(
                        query=query,
                        status="blocked",
                        summary=metrics_out.error or "SQL query blocked by read-only validator.",
                        confidence=1.0,
                        tool_calls_used=tool_calls_used,
                        citations=citations,
                        metrics_data=metrics_out,
                        retrieved_context=ctx_out.results,
                        router_decision=decision,
                        guardrail_verdict=GuardrailVerdict(
                            allowed=False,
                            reason=metrics_out.error,
                            risk_category="sql_validation",
                        ),
                        trace_id=trace_rec.trace_id,
                        latency_ms=round((time.perf_counter() - start) * 1000, 3),
                    )

            # 5. Final synthesis via LLMRouter (or deterministic grounded synthesis offline)
            with tracer.span(trace_rec, "final_synthesis") as synth_span:
                context_snippets = "\n".join(
                    f"- [{c.id}] {c.content}" for c in ctx_out.results[:3]
                )
                metrics_snippet = (
                    json.dumps(metrics_out.rows[:5])
                    if (metrics_out and metrics_out.success)
                    else "None"
                )
                synth_prompt = (
                    f"Answer the BI question concisely using verified evidence.\n"
                    f"Question: {query}\n"
                    f"SQL Metrics: {metrics_snippet}\n"
                    f"Retrieved Context:\n{context_snippets or 'None'}"
                )

                llm_resp = await llm_router.complete(
                    prompt=synth_prompt,
                    model_name=decision.selected_tier,
                    task_type="analysis",
                    json_mode=False,
                    mock_mode=mock_mode,
                )

                synth_span.prompt_tokens = int(llm_resp.get("input_tokens", 0))
                synth_span.completion_tokens = int(llm_resp.get("output_tokens", 0))
                synth_span.cost_usd = float(llm_resp.get("cost", 0.0))
                synth_span.fallback_used = bool(llm_resp.get("fallback_used", False))
                synth_span.attributes["provider"] = llm_resp.get("provider", "unknown")
                synth_span.attributes["model_id"] = llm_resp.get("model_id", decision.model_id)

            if llm_resp.get("provider") == "offline_fallback":
                parts = []
                if metrics_out and metrics_out.success and metrics_out.rows:
                    parts.append(
                        f"Metrics ({metrics_out.row_count} rows): {json.dumps(metrics_out.rows[:3])}"
                    )
                if ctx_out.results:
                    parts.append(
                        f"Context ({len(ctx_out.results)} docs): {ctx_out.results[0].content[:160]}"
                    )
                if not parts:
                    parts.append(
                        "No matching SQL metrics or knowledge-base documents were found for this query."
                    )
                summary = " | ".join(parts)
            else:
                summary = llm_resp["content"]

            confidence = (
                0.9
                if (metrics_out and metrics_out.success and metrics_out.rows)
                else (0.78 if ctx_out.results else 0.45)
            )

            return AgentStructuredResponse(
                query=query,
                status="completed",
                summary=summary,
                confidence=confidence,
                tool_calls_used=tool_calls_used,
                citations=citations,
                metrics_data=metrics_out,
                retrieved_context=ctx_out.results,
                router_decision=decision,
                guardrail_verdict=verdict,
                trace_id=trace_rec.trace_id,
                latency_ms=round((time.perf_counter() - start) * 1000, 3),
                cost_usd=float(llm_resp.get("cost", 0.0)),
            )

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