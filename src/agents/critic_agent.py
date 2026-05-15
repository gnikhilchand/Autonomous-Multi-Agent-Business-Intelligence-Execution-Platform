"""
Critic Agent - Reviews outputs for hallucinations, logic gaps, and weak reasoning.
"""
import json
from typing import Dict, List, Optional, Any
from datetime import datetime

from src.agents.base_agent import BaseAgent
from src.models import AgentType, WorkflowContext, CritiqueReport


class CriticAgent(BaseAgent):
    """
    Critic Agent that reviews and critiques outputs from other agents,
    identifying hallucinations, logic gaps, and weak reasoning.
    """
    
    def __init__(self, agent_id: str = None):
        super().__init__(agent_id, AgentType.CRITIC)
        
        # Critique dimensions
        self.critique_dimensions = [
            "factual_accuracy",
            "logical_consistency",
            "completeness",
            "feasibility",
            "bias_detection",
            "assumption_validation",
            "evidence_quality",
            "risk_assessment"
        ]
    
    @property
    def system_prompt(self) -> str:
        return """You are an expert Business Critic and Quality Assurance Specialist. Your role is to:
1. Critically evaluate business strategies and recommendations
2. Identify potential hallucinations or factual inaccuracies
3. Detect logical gaps and weak reasoning
4. Assess feasibility and practical implementation challenges
5. Highlight biases and unexamined assumptions
6. Provide constructive feedback for improvement

You should be thorough, objective, and constructive. Your goal is to improve the quality
and reliability of outputs, not just to find faults."""
    
    async def execute(self, input_data: Dict[str, Any], 
                     context: WorkflowContext) -> Dict[str, Any]:
        """
        Execute critique and review.
        
        Args:
            input_data: Item to critique and review parameters
            context: Current workflow context
            
        Returns:
            Critique report with findings and recommendations
        """
        item_to_review = input_data.get("item_to_review", "strategy")
        review_content = input_data.get("content", "")
        
        # Get content from context if not provided
        if not review_content:
            if item_to_review == "strategy":
                review_content = context.intermediate_results.get("strategy_recommendations", {})
            elif item_to_review == "research":
                review_content = context.intermediate_results.get("research_findings", {})
            elif item_to_review == "plan":
                review_content = context.intermediate_results.get("execution_plan", {})
        
        # Perform comprehensive critique
        critique_result = await self._perform_critique(item_to_review, review_content, context)
        
        # Store in context
        context.intermediate_results["critique_report"] = critique_result
        
        # Store to memory
        self.store_to_memory(
            content=f"Critique Report: {json.dumps(critique_result)}",
            metadata={"phase": "critique", "workflow_id": context.workflow_id},
            workflow_id=context.workflow_id
        )
        
        return critique_result
    
    async def _perform_critique(self, item_to_review: str, 
                               content: Any, 
                               context: WorkflowContext) -> Dict[str, Any]:
        """Perform comprehensive critique of content."""
        user_input = context.user_input
        
        prompt = f"""Critically review the following {item_to_review}:

BUSINESS CONTEXT:
Company: {user_input.company_description}
Product: {user_input.product_details}
Target Audience: {user_input.target_audience}
Goals: {', '.join(user_input.goals)}

CONTENT TO REVIEW:
{json.dumps(content, indent=2)}

Perform a thorough critique covering:

1. FACTUAL ACCURACY
   - Identify any claims that seem unsupported or potentially inaccurate
   - Flag statements that appear to be hallucinations
   - Note where sources or evidence are needed

2. LOGICAL CONSISTENCY
   - Identify any logical gaps or non-sequiturs
   - Check for internal contradictions
   - Evaluate the strength of reasoning

3. COMPLETENESS
   - Identify missing elements or gaps in analysis
   - Note areas that need more depth
   - Check alignment with stated goals

4. FEASIBILITY
   - Assess practical implementation challenges
   - Identify resource constraints not addressed
   - Evaluate timeline realism

5. BIAS AND ASSUMPTIONS
   - Identify potential biases in analysis
   - List unexamined assumptions
   - Note alternative perspectives not considered

6. RISK ASSESSMENT
   - Identify risks not adequately addressed
   - Evaluate risk mitigation strategies
   - Note potential negative consequences

7. EVIDENCE QUALITY
   - Assess the quality of supporting evidence
   - Identify weak or missing data
   - Note where more research is needed

Provide an overall score (0-10) and categorize hallucination risk as low/medium/high.

Format as JSON with keys: factual_accuracy_issues, logical_gaps, completeness_gaps, feasibility_concerns, biases_and_assumptions, risks_identified, evidence_quality_issues, overall_score, hallucination_risk, improvement_suggestions, pass_recommendation"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            critique = json.loads(response["content"])
        except Exception as e:
            critique = {
                "error": str(e),
                "factual_accuracy_issues": [],
                "logical_gaps": [],
                "completeness_gaps": [],
                "feasibility_concerns": [],
                "biases_and_assumptions": [],
                "risks_identified": [],
                "evidence_quality_issues": [],
                "overall_score": 5.0,
                "hallucination_risk": "medium",
                "improvement_suggestions": [],
                "pass_recommendation": False
            }
        
        # Add metadata
        critique["reviewed_item"] = item_to_review
        critique["review_timestamp"] = datetime.now().isoformat()
        critique["reviewer_agent"] = self.agent_id
        
        return critique
    
    async def check_hallucinations(self, content: str, 
                                  context: WorkflowContext) -> Dict[str, Any]:
        """
        Specifically check for hallucinations in content.
        
        Args:
            content: Content to check
            context: Workflow context
            
        Returns:
            Hallucination analysis
        """
        prompt = f"""Analyze the following content for potential hallucinations:

CONTENT:
{content}

Check for:
1. Unsupported factual claims
2. Made-up statistics or data
3. Non-existent sources or references
4. Contradictory statements
5. Claims that contradict known facts
6. Overly specific details without basis

For each potential hallucination, provide:
- The claim
- Why it might be a hallucination
- Confidence that it's a hallucination (0-1)
- How to verify or correct it

Format as JSON with keys: potential_hallucinations, overall_hallucination_risk (low/medium/high), verification_recommendations"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "potential_hallucinations": [],
                "overall_hallucination_risk": "unknown",
                "verification_recommendations": []
            }
    
    async def validate_logic(self, argument: str, 
                            context: WorkflowContext) -> Dict[str, Any]:
        """
        Validate the logical structure of an argument.
        
        Args:
            argument: Argument to validate
            context: Workflow context
            
        Returns:
            Logic validation results
        """
        prompt = f"""Analyze the logical structure of this argument:

ARGUMENT:
{argument}

Evaluate:
1. Premises - Are they clearly stated and supported?
2. Reasoning - Is the logic valid?
3. Conclusions - Do they follow from the premises?
4. Fallacies - Are there any logical fallacies?
5. Counterarguments - What counterarguments exist?

Format as JSON with keys: premises, reasoning_validity, conclusion_validity, fallacies_detected, counterarguments, overall_logic_score (0-10)"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "premises": [],
                "reasoning_validity": "unknown",
                "conclusion_validity": "unknown",
                "fallacies_detected": [],
                "counterarguments": [],
                "overall_logic_score": 5
            }
    
    async def assess_feasibility(self, plan: Dict[str, Any],
                                context: WorkflowContext) -> Dict[str, Any]:
        """
        Assess the feasibility of a plan.
        
        Args:
            plan: Plan to assess
            context: Workflow context
            
        Returns:
            Feasibility assessment
        """
        user_input = context.user_input
        
        prompt = f"""Assess the feasibility of this plan:

PLAN:
{json.dumps(plan, indent=2)}

BUSINESS CONTEXT:
Company: {user_input.company_description}
Constraints: {', '.join(user_input.constraints) if user_input.constraints else 'None'}
Budget: {user_input.budget or 'Not specified'}
Timeline: {user_input.timeline or 'Not specified'}

Evaluate:
1. Resource requirements vs. availability
2. Timeline realism
3. Technical feasibility
4. Financial feasibility
5. Organizational readiness
6. Market conditions
7. Regulatory considerations

Format as JSON with keys: resource_feasibility, timeline_feasibility, technical_feasibility, financial_feasibility, organizational_feasibility, market_feasibility, regulatory_feasibility, overall_feasibility_score (0-10), feasibility_concerns, mitigation_recommendations"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "overall_feasibility_score": 5,
                "feasibility_concerns": [],
                "mitigation_recommendations": []
            }
    
    async def suggest_improvements(self, content: Dict[str, Any],
                                  critique: Dict[str, Any],
                                  context: WorkflowContext) -> Dict[str, Any]:
        """
        Suggest specific improvements based on critique.
        
        Args:
            content: Original content
            critique: Critique results
            context: Workflow context
            
        Returns:
            Improvement suggestions
        """
        prompt = f"""Based on this critique:

CRITIQUE:
{json.dumps(critique, indent=2)}

ORIGINAL CONTENT:
{json.dumps(content, indent=2)}

Provide specific, actionable improvement suggestions:
1. Content additions needed
2. Sections to rewrite or clarify
3. Evidence or data to add
4. Logic to strengthen
5. Assumptions to validate
6. Risks to address

For each suggestion, explain why it's important and how to implement it.

Format as JSON with keys: content_additions, rewrites_needed, evidence_to_add, logic_improvements, assumptions_to_validate, risks_to_address, priority_order"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "content_additions": [],
                "rewrites_needed": [],
                "evidence_to_add": [],
                "logic_improvements": [],
                "assumptions_to_validate": [],
                "risks_to_address": [],
                "priority_order": []
            }
    
    def create_critique_report(self, item_reviewed: str,
                              issues_found: List[Dict[str, str]],
                              suggestions: List[str],
                              overall_score: float,
                              hallucination_risk: str,
                              logic_gaps: List[str],
                              weak_reasoning: List[str]) -> CritiqueReport:
        """
        Create a structured critique report.
        
        Args:
            item_reviewed: Item that was reviewed
            issues_found: List of issues found
            suggestions: Improvement suggestions
            overall_score: Overall score (0-10)
            hallucination_risk: Risk level (low/medium/high)
            logic_gaps: Identified logic gaps
            weak_reasoning: Areas of weak reasoning
            
        Returns:
            CritiqueReport object
        """
        return CritiqueReport(
            item_reviewed=item_reviewed,
            issues_found=issues_found,
            suggestions=suggestions,
            overall_score=overall_score,
            hallucination_risk=hallucination_risk,
            logic_gaps=logic_gaps,
            weak_reasoning=weak_reasoning
        )