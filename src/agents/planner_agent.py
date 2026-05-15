"""
Planner Agent - Converts strategy into actionable execution tasks.
"""
import json
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta

from src.agents.base_agent import BaseAgent
from src.models import AgentType, WorkflowContext, ExecutionPlan


class PlannerAgent(BaseAgent):
    """
    Planner Agent that converts strategic recommendations into
    detailed, actionable execution plans with tasks, timelines, and resources.
    """
    
    def __init__(self, agent_id: str = None):
        super().__init__(agent_id, AgentType.PLANNER)
        
        # Planning methodologies
        self.methodologies = [
            "Agile",
            "Waterfall",
            "Lean",
            "OKR",
            "SMART Goals"
        ]
    
    @property
    def system_prompt(self) -> str:
        return """You are an expert Project Manager and Strategic Planner. Your role is to:
1. Translate strategic recommendations into actionable execution plans
2. Break down complex initiatives into manageable tasks
3. Create realistic timelines with clear milestones
4. Identify resource requirements and dependencies
5. Anticipate risks and create mitigation plans
6. Define success metrics and KPIs

You should be practical, detail-oriented, and ensure plans are achievable within constraints."""
    
    async def execute(self, input_data: Dict[str, Any], 
                     context: WorkflowContext) -> Dict[str, Any]:
        """
        Execute execution planning.
        
        Args:
            input_data: Planning parameters
            context: Current workflow context
            
        Returns:
            Detailed execution plan
        """
        # Get strategy from context
        strategy = context.intermediate_results.get("strategy_recommendations", {})
        critique = context.intermediate_results.get("critique_report", {})
        
        # Generate comprehensive execution plan
        execution_plan = await self._generate_execution_plan(
            context, strategy, critique
        )
        
        # Store in context
        context.intermediate_results["execution_plan"] = execution_plan
        
        # Store to memory
        self.store_to_memory(
            content=f"Execution Plan: {json.dumps(execution_plan)}",
            metadata={"phase": "planning", "workflow_id": context.workflow_id},
            workflow_id=context.workflow_id
        )
        
        return execution_plan
    
    async def _generate_execution_plan(self, context: WorkflowContext,
                                      strategy: Dict[str, Any],
                                      critique: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive execution plan."""
        user_input = context.user_input
        
        # Apply critique improvements if available
        improvements = ""
        if critique and critique.get("improvement_suggestions"):
            improvements = f"\n\nConsider these improvements from critique:\n{json.dumps(critique.get('improvement_suggestions', []), indent=2)}"
        
        prompt = f"""Create a detailed execution plan based on:

BUSINESS CONTEXT:
Company: {user_input.company_description}
Product: {user_input.product_details}
Target Audience: {user_input.target_audience}
Goals: {', '.join(user_input.goals)}
Constraints: {', '.join(user_input.constraints) if user_input.constraints else 'None'}
Budget: {user_input.budget or 'Not specified'}
Timeline: {user_input.timeline or 'Not specified'}

STRATEGY:
{json.dumps(strategy, indent=2)}
{improvements}

Create a comprehensive execution plan with:

1. PROJECT STRUCTURE
   - Major workstreams
   - Phase breakdown
   - Deliverables for each phase

2. TASK BREAKDOWN
   - Specific actionable tasks
   - Task descriptions
   - Assignees/roles needed
   - Estimated effort (hours/days)
   - Priority level

3. TIMELINE
   - Start and end dates
   - Dependencies between tasks
   - Critical path identification
   - Buffer time for risks

4. MILESTONES
   - Key milestones
   - Success criteria for each
   - Review points

5. RESOURCE REQUIREMENTS
   - Team members and roles
   - Budget allocation
   - Tools and technology needed
   - External partners/vendors

6. RISK MANAGEMENT
   - Identified risks
   - Probability and impact
   - Mitigation strategies
   - Contingency plans

7. SUCCESS METRICS
   - KPIs for each workstream
   - Measurement methods
   - Target values
   - Review frequency

Format as JSON with keys: workstreams, tasks, timeline, milestones, resources, risks, success_metrics, dependencies, critical_path"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            plan = json.loads(response["content"])
        except Exception as e:
            plan = {
                "error": str(e),
                "workstreams": [],
                "tasks": [],
                "timeline": {},
                "milestones": [],
                "resources": [],
                "risks": [],
                "success_metrics": [],
                "dependencies": [],
                "critical_path": []
            }
        
        # Add metadata
        plan["created_at"] = datetime.now().isoformat()
        plan["planner_agent"] = self.agent_id
        
        # Generate Gantt-style timeline
        plan["gantt_chart"] = await self._generate_gantt_data(plan)
        
        return plan
    
    async def _generate_gantt_data(self, plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate Gantt chart data from plan."""
        tasks = plan.get("tasks", [])
        
        gantt_data = []
        base_date = datetime.now()
        
        for i, task in enumerate(tasks):
            # Calculate dates based on dependencies
            duration = task.get("estimated_effort", 5)
            if isinstance(duration, str):
                duration = int(''.join(filter(str.isdigit, duration)) or 5)
            
            start_date = base_date + timedelta(days=i * 2)  # Simplified scheduling
            end_date = start_date + timedelta(days=duration)
            
            gantt_data.append({
                "task_id": task.get("id", f"task_{i}"),
                "task_name": task.get("description", f"Task {i}"),
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "duration": duration,
                "progress": 0,
                "dependencies": task.get("dependencies", []),
                "assignee": task.get("assignee", "Unassigned"),
                "priority": task.get("priority", "Medium")
            })
        
        return gantt_data
    
    async def create_detailed_tasks(self, workstream: str,
                                   strategy: Dict[str, Any],
                                   context: WorkflowContext) -> List[Dict[str, Any]]:
        """
        Create detailed tasks for a specific workstream.
        
        Args:
            workstream: Workstream name
            strategy: Strategy to base tasks on
            context: Workflow context
            
        Returns:
            List of detailed tasks
        """
        user_input = context.user_input
        
        prompt = f"""Break down the following into detailed tasks for the {workstream} workstream:

Strategy:
{json.dumps(strategy, indent=2)}

Business Context:
Company: {user_input.company_description}
Goals: {', '.join(user_input.goals)}

For each task, provide:
1. Task ID (unique identifier)
2. Task name
3. Detailed description
4. Estimated effort (in hours or days)
5. Required skills/roles
6. Dependencies (other tasks this depends on)
7. Priority (High/Medium/Low)
8. Success criteria

Format as JSON array with keys: id, name, description, effort, required_skills, dependencies, priority, success_criteria"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            data = json.loads(response["content"])
            if isinstance(data, dict):
                data = [data]
            return data
        except Exception as e:
            return [
                {
                    "id": f"{workstream}_task_1",
                    "name": f"Initial {workstream} task",
                    "description": "First task in workstream",
                    "effort": "8 hours",
                    "required_skills": ["General"],
                    "dependencies": [],
                    "priority": "High",
                    "success_criteria": "Task completed"
                }
            ]
    
    async def estimate_resources(self, tasks: List[Dict[str, Any]],
                                context: WorkflowContext) -> Dict[str, Any]:
        """
        Estimate resource requirements for tasks.
        
        Args:
            tasks: List of tasks
            context: Workflow context
            
        Returns:
            Resource estimation
        """
        user_input = context.user_input
        
        prompt = f"""Estimate resources needed for these tasks:

Tasks:
{json.dumps(tasks, indent=2)}

Business Context:
Budget: {user_input.budget or 'Not specified'}
Timeline: {user_input.timeline or 'Not specified'}

Provide:
1. Team composition and headcount
2. Skill requirements
3. Budget breakdown
4. Tools and technology
5. Infrastructure needs
6. External resources needed

Format as JSON with keys: team_composition, skill_requirements, budget_breakdown, tools_and_technology, infrastructure_needs, external_resources"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "team_composition": [],
                "skill_requirements": [],
                "budget_breakdown": {},
                "tools_and_technology": [],
                "infrastructure_needs": [],
                "external_resources": []
            }
    
    async def create_milestone_plan(self, timeline: Dict[str, Any],
                                   context: WorkflowContext) -> List[Dict[str, Any]]:
        """
        Create milestone plan from timeline.
        
        Args:
            timeline: Timeline data
            context: Workflow context
            
        Returns:
            List of milestones
        """
        prompt = f"""Based on this timeline, define key milestones:

Timeline:
{json.dumps(timeline, indent=2)}

For each milestone, provide:
1. Milestone name
2. Target date
3. Description
4. Deliverables
5. Success criteria
6. Stakeholders to notify
7. Go/no-go decision points

Format as JSON array with keys: name, target_date, description, deliverables, success_criteria, stakeholders, decision_point"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            data = json.loads(response["content"])
            if isinstance(data, dict):
                data = [data]
            return data
        except Exception as e:
            return [
                {
                    "name": "Project Kickoff",
                    "target_date": datetime.now().isoformat(),
                    "description": "Project initiation",
                    "deliverables": ["Project charter", "Team assembled"],
                    "success_criteria": "Team aligned and ready",
                    "stakeholders": ["All"],
                    "decision_point": True
                }
            ]
    
    async def assess_risks(self, plan: Dict[str, Any],
                          context: WorkflowContext) -> List[Dict[str, Any]]:
        """
        Assess risks in the execution plan.
        
        Args:
            plan: Execution plan
            context: Workflow context
            
        Returns:
            List of identified risks
        """
        user_input = context.user_input
        
        prompt = f"""Identify and analyze risks for this execution plan:

Plan:
{json.dumps(plan, indent=2)}

Business Context:
Constraints: {', '.join(user_input.constraints) if user_input.constraints else 'None'}

For each risk, provide:
1. Risk description
2. Category (Technical, Financial, Operational, Market, etc.)
3. Probability (Low/Medium/High)
4. Impact (Low/Medium/High)
5. Risk score (Probability x Impact)
6. Mitigation strategies
7. Contingency plan
8. Owner/monitor

Format as JSON array with keys: description, category, probability, impact, risk_score, mitigation_strategies, contingency_plan, owner"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            data = json.loads(response["content"])
            if isinstance(data, dict):
                data = [data]
            return data
        except Exception as e:
            return [
                {
                    "description": "Resource constraints",
                    "category": "Operational",
                    "probability": "Medium",
                    "impact": "High",
                    "risk_score": "High",
                    "mitigation_strategies": ["Early resource planning", "Backup resources"],
                    "contingency_plan": "Engage contractors",
                    "owner": "Project Manager"
                }
            ]
    
    def create_execution_plan(self, objective: str,
                            tasks: List[Dict[str, Any]],
                            timeline: Dict[str, str],
                            resources_required: List[str],
                            milestones: List[Dict[str, Any]],
                            dependencies: List[Dict[str, str]],
                            risks: List[Dict[str, str]]) -> ExecutionPlan:
        """
        Create a structured execution plan.
        
        Args:
            objective: Plan objective
            tasks: List of tasks
            timeline: Timeline information
            resources_required: Required resources
            milestones: List of milestones
            dependencies: Task dependencies
            risks: Identified risks
            
        Returns:
            ExecutionPlan object
        """
        return ExecutionPlan(
            objective=objective,
            tasks=tasks,
            timeline=timeline,
            resources_required=resources_required,
            milestones=milestones,
            dependencies=dependencies,
            risks=risks
        )