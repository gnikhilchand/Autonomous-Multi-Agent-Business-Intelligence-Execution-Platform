"""
QA Agent - Validates completeness and structure of outputs.
"""
import json
from typing import Dict, List, Optional, Any
from datetime import datetime

from src.agents.base_agent import BaseAgent
from src.models import AgentType, WorkflowContext, QAValidation


class QAAgent(BaseAgent):
    """
    QA Agent that validates the completeness, structure, and quality
    of outputs before final delivery.
    """
    
    def __init__(self, agent_id: str = None):
        super().__init__(agent_id, AgentType.QA)
        
        # Validation criteria
        self.validation_criteria = [
            "completeness",
            "structure",
            "clarity",
            "actionability",
            "consistency",
            "alignment_with_goals",
            "evidence_support",
            "format_compliance"
        ]
    
    @property
    def system_prompt(self) -> str:
        return """You are an expert Quality Assurance Specialist. Your role is to:
1. Validate that all outputs meet quality standards
2. Check for completeness and proper structure
3. Ensure recommendations are actionable and clear
4. Verify alignment with original goals and constraints
5. Identify any missing elements or gaps
6. Provide a final quality score and pass/fail recommendation

You should be thorough, objective, and maintain high quality standards."""
    
    async def execute(self, input_data: Dict[str, Any], 
                     context: WorkflowContext) -> Dict[str, Any]:
        """
        Execute QA validation.
        
        Args:
            input_data: Item to validate and validation criteria
            context: Current workflow context
            
        Returns:
            QA validation results
        """
        item_to_validate = input_data.get("item_to_validate", "final_report")
        validation_type = input_data.get("validation_type", "comprehensive")
        
        # Get content to validate from context
        content_to_validate = self._get_content_to_validate(item_to_validate, context)
        
        # Perform validation
        validation_result = await self._perform_validation(
            item_to_validate, content_to_validate, context, validation_type
        )
        
        # Store in context
        context.intermediate_results["qa_validation"] = validation_result
        
        # Store to memory
        self.store_to_memory(
            content=f"QA Validation: {json.dumps(validation_result)}",
            metadata={"phase": "validation", "workflow_id": context.workflow_id},
            workflow_id=context.workflow_id
        )
        
        return validation_result
    
    def _get_content_to_validate(self, item: str, context: WorkflowContext) -> Any:
        """Get content to validate from context."""
        if item == "final_report":
            return {
                "input_analysis": context.intermediate_results.get("input_analysis", {}),
                "research_findings": context.intermediate_results.get("research_findings", {}),
                "strategy_recommendations": context.intermediate_results.get("strategy_recommendations", {}),
                "critique_report": context.intermediate_results.get("critique_report", {}),
                "execution_plan": context.intermediate_results.get("execution_plan", {}),
                "synthesized_report": context.intermediate_results.get("synthesized_report", {})
            }
        elif item == "research":
            return context.intermediate_results.get("research_findings", {})
        elif item == "strategy":
            return context.intermediate_results.get("strategy_recommendations", {})
        elif item == "plan":
            return context.intermediate_results.get("execution_plan", {})
        else:
            return context.intermediate_results.get(item, {})
    
    async def _perform_validation(self, item: str, content: Any,
                                 context: WorkflowContext,
                                 validation_type: str) -> Dict[str, Any]:
        """Perform comprehensive validation."""
        user_input = context.user_input
        
        prompt = f"""Perform QA validation on the following {item}:

BUSINESS REQUIREMENTS:
Company: {user_input.company_description}
Goals: {', '.join(user_input.goals)}
Constraints: {', '.join(user_input.constraints) if user_input.constraints else 'None'}

CONTENT TO VALIDATE:
{json.dumps(content, indent=2) if isinstance(content, dict) else str(content)[:2000]}

Validation Type: {validation_type}

Perform thorough validation covering:

1. COMPLETENESS
   - Are all required sections present?
   - Are all goals addressed?
   - Are there any missing critical elements?

2. STRUCTURE
   - Is the content well-organized?
   - Is the formatting consistent?
   - Is the information easy to navigate?

3. CLARITY
   - Is the language clear and unambiguous?
   - Are recommendations specific and actionable?
   - Is the reasoning easy to follow?

4. CONSISTENCY
   - Is the content internally consistent?
   - Does it align with the business context?
   - Are there any contradictions?

5. ACTIONABILITY
   - Are recommendations implementable?
   - Are next steps clear?
   - Are success metrics defined?

6. EVIDENCE SUPPORT
   - Are claims supported by data or research?
   - Are sources properly referenced?
   - Is the evidence quality sufficient?

Provide:
- Pass/Fail recommendation
- Score (0-100)
- List of missing elements
- Suggestions for improvement
- Critical issues (if any)

Format as JSON with keys: is_complete, is_well_structured, missing_elements, suggestions, passed, score, critical_issues, validation_details"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            validation = json.loads(response["content"])
        except Exception as e:
            validation = {
                "error": str(e),
                "is_complete": False,
                "is_well_structured": False,
                "missing_elements": ["Validation encountered an error"],
                "suggestions": ["Please review manually"],
                "passed": False,
                "score": 0,
                "critical_issues": [str(e)],
                "validation_details": {}
            }
        
        # Add metadata
        validation["item_validated"] = item
        validation["validation_type"] = validation_type
        validation["validated_at"] = datetime.now().isoformat()
        validation["validator_agent"] = self.agent_id
        
        return validation
    
    async def validate_completeness(self, content: Dict[str, Any],
                                   required_elements: List[str],
                                   context: WorkflowContext) -> Dict[str, Any]:
        """
        Validate that all required elements are present.
        
        Args:
            content: Content to validate
            required_elements: List of required elements
            context: Workflow context
            
        Returns:
            Completeness validation results
        """
        prompt = f"""Check if the following content contains all required elements:

Required Elements: {', '.join(required_elements)}

Content:
{json.dumps(content, indent=2)}

For each required element, indicate:
1. Whether it's present
2. Quality of the content (Good/Fair/Poor/Missing)
3. Notes or suggestions

Format as JSON with keys: element_check (array of {{element, present, quality, notes}}), overall_completeness_score (0-100), missing_elements, recommendations"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "element_check": [],
                "overall_completeness_score": 0,
                "missing_elements": required_elements,
                "recommendations": []
            }
    
    async def validate_structure(self, content: Dict[str, Any],
                                expected_structure: Dict[str, Any],
                                context: WorkflowContext) -> Dict[str, Any]:
        """
        Validate content structure matches expected format.
        
        Args:
            content: Content to validate
            expected_structure: Expected structure template
            context: Workflow context
            
        Returns:
            Structure validation results
        """
        prompt = f"""Validate that the content follows the expected structure:

Expected Structure:
{json.dumps(expected_structure, indent=2)}

Actual Content:
{json.dumps(content, indent=2)}

Check:
1. Are all expected sections present?
2. Is the hierarchy correct?
3. Are data types correct?
4. Is formatting consistent?

Format as JSON with keys: structure_valid, missing_sections, extra_sections, hierarchy_issues, formatting_issues, suggestions"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "structure_valid": False,
                "missing_sections": [],
                "extra_sections": [],
                "hierarchy_issues": [],
                "formatting_issues": [],
                "suggestions": []
            }
    
    async def validate_actionability(self, recommendations: List[Dict[str, Any]],
                                    context: WorkflowContext) -> Dict[str, Any]:
        """
        Validate that recommendations are actionable.
        
        Args:
            recommendations: List of recommendations
            context: Workflow context
            
        Returns:
            Actionability validation results
        """
        prompt = f"""Evaluate the actionability of these recommendations:

Recommendations:
{json.dumps(recommendations, indent=2)}

For each recommendation, evaluate:
1. Is it specific and clear?
2. Does it have a clear owner/role?
3. Is there a timeline?
4. Are success metrics defined?
5. Is it feasible given constraints?
6. Does it have a clear next step?

Format as JSON with keys: recommendation_evaluations (array), overall_actionability_score (0-100), recommendations_needing_revision, improvement_suggestions"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "recommendation_evaluations": [],
                "overall_actionability_score": 0,
                "recommendations_needing_revision": [],
                "improvement_suggestions": []
            }
    
    async def validate_goal_alignment(self, content: Dict[str, Any],
                                     goals: List[str],
                                     context: WorkflowContext) -> Dict[str, Any]:
        """
        Validate that content aligns with stated goals.
        
        Args:
            content: Content to validate
            goals: List of goals to check alignment with
            context: Workflow context
            
        Returns:
            Goal alignment validation results
        """
        user_input = context.user_input
        
        prompt = f"""Check if the content aligns with the stated goals:

Goals: {', '.join(goals)}

Business Context:
Company: {user_input.company_description}
Product: {user_input.product_details}

Content:
{json.dumps(content, indent=2)[:2000]}

For each goal, evaluate:
1. Is the goal addressed?
2. How well is it addressed?
3. Are there specific recommendations for this goal?
4. Are success metrics aligned?

Format as JSON with keys: goal_alignment (array of {{goal, addressed, quality, recommendations, metrics}}), overall_alignment_score (0-100), unaddressed_goals, suggestions"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "goal_alignment": [],
                "overall_alignment_score": 0,
                "unaddressed_goals": goals,
                "suggestions": []
            }
    
    async def run_full_validation_suite(self, context: WorkflowContext) -> Dict[str, Any]:
        """
        Run a full validation suite on all outputs.
        
        Args:
            context: Workflow context
            
        Returns:
            Comprehensive validation results
        """
        # Get all content
        content_to_validate = self._get_content_to_validate("final_report", context)
        
        # Run all validations
        validations = {}
        
        # Completeness check
        required_elements = [
            "executive_summary",
            "market_analysis",
            "strategic_recommendations",
            "execution_plan",
            "success_metrics"
        ]
        validations["completeness"] = await self.validate_completeness(
            content_to_validate, required_elements, context
        )
        
        # Structure check
        expected_structure = {
            "executive_summary": "string",
            "market_analysis": "object",
            "strategic_recommendations": "array",
            "execution_plan": "object",
            "success_metrics": "array"
        }
        validations["structure"] = await self.validate_structure(
            content_to_validate, expected_structure, context
        )
        
        # Actionability check
        recommendations = content_to_validate.get("strategic_recommendations", {})
        if isinstance(recommendations, dict):
            recommendations = recommendations.get("recommendations", [])
        if isinstance(recommendations, list) and recommendations:
            validations["actionability"] = await self.validate_actionability(
                recommendations, context
            )
        
        # Goal alignment check
        validations["goal_alignment"] = await self.validate_goal_alignment(
            content_to_validate, context.user_input.goals, context
        )
        
        # Calculate overall score
        scores = [v.get("overall_alignment_score", 0) if "goal_alignment" in k else 
                  v.get("overall_actionability_score", 0) if "actionability" in k else
                  v.get("overall_completeness_score", 0) if "completeness" in k else
                  50 for k, v in validations.items()]
        
        overall_score = sum(scores) / len(scores) if scores else 0
        
        return {
            "validations": validations,
            "overall_score": overall_score,
            "passed": overall_score >= 70,
            "validated_at": datetime.now().isoformat(),
            "validator_agent": self.agent_id
        }
    
    def create_qa_validation(self, item_validated: str,
                            is_complete: bool,
                            is_well_structured: bool,
                            missing_elements: List[str],
                            suggestions: List[str],
                            passed: bool,
                            score: float) -> QAValidation:
        """
        Create a structured QA validation result.
        
        Args:
            item_validated: Item that was validated
            is_complete: Whether content is complete
            is_well_structured: Whether content is well structured
            missing_elements: List of missing elements
            suggestions: Improvement suggestions
            passed: Whether validation passed
            score: Quality score (0-100)
            
        Returns:
            QAValidation object
        """
        return QAValidation(
            item_validated=item_validated,
            is_complete=is_complete,
            is_well_structured=is_well_structured,
            missing_elements=missing_elements,
            suggestions=suggestions,
            passed=passed,
            score=score
        )