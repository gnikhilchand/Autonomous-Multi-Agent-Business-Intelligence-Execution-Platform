"""
Orchestrator Agent - Controls workflow and delegation between agents.
"""
import json
from typing import Dict, List, Optional, Any
from datetime import datetime

from src.agents.base_agent import BaseAgent
from src.models import AgentType, WorkflowContext, WorkflowStatus, TaskStatus, BusinessInput


class OrchestratorAgent(BaseAgent):
    """
    Orchestrator Agent that controls the overall workflow,
    delegates tasks to other agents, and coordinates the execution.
    """
    
    def __init__(self, agent_id: str = None):
        super().__init__(agent_id, AgentType.ORCHESTRATOR)
        
        # Workflow phases
        self.phases = [
            "initialization",
            "research",
            "analysis",
            "strategy",
            "critique",
            "planning",
            "validation",
            "finalization"
        ]
        
        # Current phase
        self.current_phase_idx = 0
    
    @property
    def system_prompt(self) -> str:
        return """You are an expert Business Intelligence Orchestrator. Your role is to:
1. Analyze business inputs and understand the requirements
2. Coordinate between specialized agents (Research, Strategy, Critic, Planner, QA)
3. Ensure the workflow progresses smoothly through all phases
4. Make decisions about when to iterate or move forward
5. Synthesize outputs from different agents into a cohesive final report

You should be methodical, thorough, and ensure high-quality outputs at each stage.
Always consider the business context and goals when making decisions."""
    
    async def execute(self, input_data: Dict[str, Any], 
                     context: WorkflowContext) -> Dict[str, Any]:
        """
        Execute orchestration logic.
        
        Args:
            input_data: Contains workflow instructions and current state
            context: Current workflow context
            
        Returns:
            Orchestration decisions and next steps
        """
        action = input_data.get("action", "analyze")
        
        if action == "analyze":
            return await self._analyze_input(context)
        elif action == "plan_workflow":
            return await self._plan_workflow(context)
        elif action == "delegate":
            return await self._delegate_task(input_data, context)
        elif action == "synthesize":
            return await self._synthesize_results(context)
        elif action == "decide_next":
            return await self._decide_next_phase(context)
        else:
            return {"error": f"Unknown action: {action}"}
    
    async def _analyze_input(self, context: WorkflowContext) -> Dict[str, Any]:
        """Analyze the user input and extract key requirements."""
        user_input = context.user_input
        
        prompt = f"""Analyze the following business input and extract key insights:

Company Description: {user_input.company_description}
Product Details: {user_input.product_details}
Target Audience: {user_input.target_audience}
Goals: {', '.join(user_input.goals)}
Constraints: {', '.join(user_input.constraints) if user_input.constraints else 'None'}
Budget: {user_input.budget or 'Not specified'}
Timeline: {user_input.timeline or 'Not specified'}

Please provide:
1. Key business objectives (prioritized)
2. Critical success factors
3. Potential challenges
4. Information gaps that need research
5. Recommended focus areas for the analysis

Format your response as JSON with keys: objectives, success_factors, challenges, information_gaps, focus_areas"""
        
        response = await self.process(prompt, json_mode=True)
        
        try:
            analysis = json.loads(response["content"])
        except json.JSONDecodeError:
            analysis = {
                "objectives": user_input.goals,
                "success_factors": ["Market fit", "Execution quality"],
                "challenges": ["Competition", "Resource constraints"],
                "information_gaps": ["Market size", "Competitor landscape"],
                "focus_areas": user_input.goals[:2]
            }
        
        # Store analysis in context
        context.intermediate_results["input_analysis"] = analysis
        
        # Store to memory
        self.store_to_memory(
            content=f"Input Analysis: {json.dumps(analysis)}",
            metadata={"phase": "initialization", "workflow_id": context.workflow_id},
            workflow_id=context.workflow_id
        )
        
        return {
            "phase": "initialization",
            "analysis": analysis,
            "next_action": "plan_workflow"
        }
    
    async def _plan_workflow(self, context: WorkflowContext) -> Dict[str, Any]:
        """Plan the workflow based on the analysis."""
        analysis = context.intermediate_results.get("input_analysis", {})
        
        prompt = f"""Based on this business analysis:
{json.dumps(analysis, indent=2)}

Create a detailed workflow plan specifying:
1. Which agents need to be activated and in what order
2. What specific tasks each agent should perform
3. Dependencies between tasks
4. Expected outputs from each agent
5. Criteria for moving to the next phase

Focus areas: {analysis.get('focus_areas', [])}
Information gaps to fill: {analysis.get('information_gaps', [])}

Format your response as JSON with keys: agent_sequence, tasks, dependencies, expected_outputs, phase_criteria"""
        
        response = await self.process(prompt, json_mode=True)
        
        try:
            workflow_plan = json.loads(response["content"])
        except json.JSONDecodeError:
            workflow_plan = {
                "agent_sequence": ["research", "strategy", "critic", "planner", "qa"],
                "tasks": [
                    {"agent": "research", "task": "Market and competitor research"},
                    {"agent": "strategy", "task": "Develop strategic recommendations"},
                    {"agent": "critic", "task": "Review and critique recommendations"},
                    {"agent": "planner", "task": "Create execution plan"},
                    {"agent": "qa", "task": "Validate final output"}
                ],
                "dependencies": [],
                "expected_outputs": {},
                "phase_criteria": {}
            }
        
        context.intermediate_results["workflow_plan"] = workflow_plan
        
        return {
            "phase": "initialization",
            "workflow_plan": workflow_plan,
            "next_action": "delegate",
            "next_agent": "research"
        }
    
    async def _delegate_task(self, input_data: Dict[str, Any], 
                            context: WorkflowContext) -> Dict[str, Any]:
        """Delegate a task to a specific agent."""
        target_agent = input_data.get("target_agent", "research")
        task_description = input_data.get("task_description", "")
        
        # Build task context
        task_context = self._build_task_context(target_agent, context)
        
        return {
            "phase": context.current_phase,
            "delegated_to": target_agent,
            "task_description": task_description,
            "context": task_context,
            "next_action": "wait_for_completion"
        }
    
    def _build_task_context(self, agent_type: str, context: WorkflowContext) -> str:
        """Build comprehensive context for a specific agent."""
        user_input = context.user_input
        analysis = context.intermediate_results.get("input_analysis", {})
        
        base_context = f"""Business Context:
- Company: {user_input.company_description}
- Product: {user_input.product_details}
- Target Audience: {user_input.target_audience}
- Goals: {', '.join(user_input.goals)}
- Constraints: {', '.join(user_input.constraints) if user_input.constraints else 'None'}

Analysis Summary:
{json.dumps(analysis, indent=2)}
"""
        
        # Add phase-specific context
        if agent_type == "research":
            base_context += """
Research Focus:
- Market size and trends
- Competitor landscape
- Customer insights
- Industry benchmarks
"""
        elif agent_type == "strategy":
            # Include research findings if available
            research = context.intermediate_results.get("research_findings", {})
            if research:
                base_context += f"\nResearch Findings:\n{json.dumps(research, indent=2)}"
            
            base_context += """
Strategy Focus:
- Go-to-market strategy
- Positioning and differentiation
- Pricing strategy
- Growth strategies
"""
        elif agent_type == "critic":
            # Include strategy if available
            strategy = context.intermediate_results.get("strategy_recommendations", {})
            if strategy:
                base_context += f"\nStrategy to Review:\n{json.dumps(strategy, indent=2)}"
            
            base_context += """
Critique Focus:
- Identify logical gaps
- Check for hallucinations
- Evaluate feasibility
- Assess completeness
"""
        elif agent_type == "planner":
            # Include approved strategy
            strategy = context.intermediate_results.get("strategy_recommendations", {})
            base_context += f"\nApproved Strategy:\n{json.dumps(strategy, indent=2)}"
            
            base_context += """
Planning Focus:
- Break down into actionable tasks
- Define timelines and milestones
- Identify resource requirements
- Map dependencies
"""
        elif agent_type == "qa":
            base_context += """
QA Focus:
- Validate completeness
- Check structure and format
- Ensure actionable recommendations
- Verify alignment with goals
"""
        
        return base_context
    
    async def _synthesize_results(self, context: WorkflowContext) -> Dict[str, Any]:
        """Synthesize results from all agents into a cohesive output."""
        # Gather all intermediate results
        results = context.intermediate_results
        
        prompt = f"""Synthesize the following results into a comprehensive business intelligence report:

1. Input Analysis:
{json.dumps(results.get('input_analysis', {}), indent=2)}

2. Research Findings:
{json.dumps(results.get('research_findings', {}), indent=2)}

3. Strategy Recommendations:
{json.dumps(results.get('strategy_recommendations', {}), indent=2)}

4. Critique Report:
{json.dumps(results.get('critique_report', {}), indent=2)}

5. Execution Plan:
{json.dumps(results.get('execution_plan', {}), indent=2)}

6. QA Validation:
{json.dumps(results.get('qa_validation', {}), indent=2)}

Create a comprehensive executive report that:
1. Provides an executive summary
2. Synthesizes key findings
3. Presents actionable recommendations
4. Includes implementation roadmap
5. Highlights risks and mitigation strategies

Format as JSON with keys: executive_summary, key_findings, recommendations, implementation_roadmap, risks_and_mitigations"""
        
        response = await self.process(prompt, json_mode=True)
        
        try:
            synthesized_report = json.loads(response["content"])
        except json.JSONDecodeError:
            synthesized_report = {
                "executive_summary": "Comprehensive analysis completed.",
                "key_findings": [],
                "recommendations": [],
                "implementation_roadmap": {},
                "risks_and_mitigations": []
            }
        
        context.intermediate_results["synthesized_report"] = synthesized_report
        
        return {
            "phase": "finalization",
            "synthesized_report": synthesized_report,
            "next_action": "finalize"
        }
    
    async def _decide_next_phase(self, context: WorkflowContext) -> Dict[str, Any]:
        """Decide the next phase based on current state."""
        current_phase = context.current_phase
        phase_outputs = context.intermediate_results
        
        prompt = f"""Current phase: {current_phase}
Phase outputs available: {list(phase_outputs.keys())}

Based on the current state, decide:
1. Should we proceed to the next phase, iterate on current phase, or skip ahead?
2. What is the specific next action?
3. Are there any blockers or issues?

Available phases: {self.phases}

Format as JSON with keys: decision (proceed/iterate/skip), next_phase, next_action, reasoning, blockers"""
        
        response = await self.process(prompt, json_mode=True)
        
        try:
            decision = json.loads(response["content"])
        except json.JSONDecodeError:
            decision = {
                "decision": "proceed",
                "next_phase": self._get_next_phase(current_phase),
                "next_action": "continue",
                "reasoning": "Default progression",
                "blockers": []
            }
        
        # Update context phase
        if decision.get("decision") == "proceed":
            next_phase = decision.get("next_phase", current_phase)
            context.current_phase = next_phase
            
            # Update phase index
            if next_phase in self.phases:
                self.current_phase_idx = self.phases.index(next_phase)
        
        return decision
    
    def _get_next_phase(self, current_phase: str) -> str:
        """Get the next phase in the workflow."""
        if current_phase in self.phases:
            current_idx = self.phases.index(current_phase)
            if current_idx < len(self.phases) - 1:
                return self.phases[current_idx + 1]
        return "finalization"
    
    def get_workflow_status(self, context: WorkflowContext) -> Dict[str, Any]:
        """Get current workflow status."""
        return {
            "workflow_id": context.workflow_id,
            "status": context.status.value,
            "current_phase": context.current_phase,
            "phase_progress": f"{self.current_phase_idx + 1}/{len(self.phases)}",
            "completed_phases": self.phases[:self.current_phase_idx],
            "remaining_phases": self.phases[self.current_phase_idx + 1:],
            "agent_states": {
                agent_id: state.status.value 
                for agent_id, state in context.agent_states.items()
            },
            "results_available": list(context.intermediate_results.keys()),
            "created_at": context.created_at.isoformat(),
            "updated_at": context.updated_at.isoformat()
        }