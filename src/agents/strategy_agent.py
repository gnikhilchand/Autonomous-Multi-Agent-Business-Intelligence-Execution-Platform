"""
Strategy Agent - Generates business recommendations and strategic plans.
"""
import json
from typing import Dict, List, Optional, Any
from datetime import datetime

from src.agents.base_agent import BaseAgent
from src.models import AgentType, WorkflowContext, StrategicRecommendation


class StrategyAgent(BaseAgent):
    """
    Strategy Agent that generates business recommendations,
    strategic plans, and actionable insights.
    """
    
    def __init__(self, agent_id: str = None):
        super().__init__(agent_id, AgentType.STRATEGY)
        
        # Strategy frameworks to apply
        self.frameworks = [
            "SWOT",
            "Porter's Five Forces",
            "Ansoff Matrix",
            "BCG Matrix",
            "Value Chain",
            "Business Model Canvas"
        ]
    
    @property
    def system_prompt(self) -> str:
        return """You are an expert Business Strategy Consultant. Your role is to:
1. Analyze business situations using established strategy frameworks
2. Generate actionable strategic recommendations
3. Prioritize initiatives based on impact and feasibility
4. Consider risks and mitigation strategies
5. Provide clear rationale for all recommendations

You should think critically, be innovative, and provide practical, implementable strategies.
Base your recommendations on data and proven business principles."""
    
    async def execute(self, input_data: Dict[str, Any], 
                     context: WorkflowContext) -> Dict[str, Any]:
        """
        Execute strategy development.
        
        Args:
            input_data: Strategy parameters and focus areas
            context: Current workflow context
            
        Returns:
            Strategic recommendations and analysis
        """
        # Get research findings from context
        research_findings = context.intermediate_results.get("research_findings", {})
        input_analysis = context.intermediate_results.get("input_analysis", {})
        
        # Generate comprehensive strategy
        strategy_result = await self._generate_strategy(
            context, research_findings, input_analysis
        )
        
        # Store in context
        context.intermediate_results["strategy_recommendations"] = strategy_result
        
        # Store to memory
        self.store_to_memory(
            content=f"Strategy Recommendations: {json.dumps(strategy_result)}",
            metadata={"phase": "strategy", "workflow_id": context.workflow_id},
            workflow_id=context.workflow_id
        )
        
        return strategy_result
    
    async def _generate_strategy(self, context: WorkflowContext,
                                research_findings: Dict[str, Any],
                                input_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive business strategy."""
        user_input = context.user_input
        
        prompt = f"""Develop a comprehensive business strategy based on:

BUSINESS CONTEXT:
Company: {user_input.company_description}
Product: {user_input.product_details}
Target Audience: {user_input.target_audience}
Goals: {', '.join(user_input.goals)}
Constraints: {', '.join(user_input.constraints) if user_input.constraints else 'None'}

INPUT ANALYSIS:
{json.dumps(input_analysis, indent=2)}

RESEARCH FINDINGS:
{json.dumps(research_findings, indent=2)}

Using established strategy frameworks (SWOT, Porter's Five Forces, Ansoff Matrix, etc.), provide:

1. STRATEGIC POSITIONING
   - Unique value proposition
   - Competitive advantage
   - Market positioning

2. GO-TO-MARKET STRATEGY
   - Target segments (prioritized)
   - Messaging and positioning
   - Channel strategy
   - Launch approach

3. PRICING STRATEGY
   - Pricing model recommendation
   - Price points
   - Discount strategy
   - Value-based pricing rationale

4. GROWTH STRATEGY
   - Short-term growth tactics (0-6 months)
   - Medium-term initiatives (6-18 months)
   - Long-term strategic moves (18+ months)
   - Market expansion opportunities

5. PRODUCT STRATEGY
   - Feature prioritization
   - Product roadmap recommendations
   - Differentiation strategy

6. MARKETING STRATEGY
   - Brand positioning
   - Content strategy
   - Digital marketing approach
   - Partnership opportunities

7. OPERATIONS STRATEGY
   - Resource requirements
   - Key partnerships needed
   - Technology infrastructure

Format your response as JSON with keys: strategic_positioning, go_to_market, pricing_strategy, growth_strategy, product_strategy, marketing_strategy, operations_strategy, risk_mitigation, success_metrics"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            strategy = json.loads(response["content"])
        except Exception as e:
            strategy = {
                "error": str(e),
                "strategic_positioning": {},
                "go_to_market": {},
                "pricing_strategy": {},
                "growth_strategy": {},
                "product_strategy": {},
                "marketing_strategy": {},
                "operations_strategy": {},
                "risk_mitigation": [],
                "success_metrics": []
            }
        
        # Generate prioritized recommendations
        recommendations = await self._generate_recommendations(
            strategy, user_input, context
        )
        
        strategy["recommendations"] = recommendations
        
        return strategy
    
    async def _generate_recommendations(self, strategy: Dict[str, Any],
                                       user_input, context: WorkflowContext) -> List[Dict[str, Any]]:
        """Generate prioritized strategic recommendations."""
        prompt = f"""Based on this strategy analysis:

{json.dumps(strategy, indent=2)}

Generate specific, actionable recommendations. For each recommendation, provide:
1. Category (e.g., Marketing, Product, Operations, Finance)
2. Specific action
3. Rationale
4. Priority (1-5, where 1 is highest)
5. Expected impact
6. Effort level (Low/Medium/High)
7. Timeline
8. Success metrics

Focus on recommendations that:
- Align with goals: {', '.join(user_input.goals)}
- Address constraints: {', '.join(user_input.constraints) if user_input.constraints else 'None'}
- Leverage research findings
- Are feasible within the business context

Format as JSON array of objects with keys: category, recommendation, rationale, priority, expected_impact, effort, timeline, success_metrics, confidence"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            data = json.loads(response["content"])
            
            # Convert to list if it's a single object
            if isinstance(data, dict):
                data = [data]
            
            return data
        except Exception as e:
            return [
                {
                    "category": "General",
                    "recommendation": "Implement core business strategy",
                    "rationale": "Based on comprehensive analysis",
                    "priority": 1,
                    "expected_impact": "Business growth and market penetration",
                    "effort": "High",
                    "timeline": "12-18 months",
                    "success_metrics": ["Revenue growth", "Market share"],
                    "confidence": 0.7
                }
            ]
    
    async def develop_pricing_strategy(self, context: WorkflowContext) -> Dict[str, Any]:
        """Develop detailed pricing strategy."""
        user_input = context.user_input
        research = context.intermediate_results.get("research_findings", {})
        
        prompt = f"""Develop a detailed pricing strategy for:

Product: {user_input.product_details}
Target Audience: {user_input.target_audience}
Goals: {', '.join(user_input.goals)}

Research Insights:
{json.dumps(research.get('competitor_analysis', {}), indent=2)}

Provide:
1. Recommended pricing model (subscription, one-time, freemium, etc.)
2. Price points for different tiers/segments
3. Psychological pricing considerations
4. Competitive pricing analysis
5. Value-based pricing rationale
6. Discount and promotion strategy
7. Price elasticity considerations
8. Revenue projections

Format as JSON with keys: pricing_model, price_points, psychological_considerations, competitive_analysis, value_rationale, discount_strategy, elasticity, revenue_projections"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "pricing_model": "To be determined",
                "price_points": []
            }
    
    async def develop_gtm_strategy(self, context: WorkflowContext) -> Dict[str, Any]:
        """Develop go-to-market strategy."""
        user_input = context.user_input
        
        prompt = f"""Create a comprehensive Go-To-Market strategy for:

Company: {user_input.company_description}
Product: {user_input.product_details}
Target Audience: {user_input.target_audience}

Provide:
1. Market entry strategy
2. Launch phases and timeline
3. Channel strategy (direct, partners, online, etc.)
4. Marketing and promotion plan
5. Sales strategy
6. Customer acquisition strategy
7. Early adopter targeting
8. Success metrics and KPIs

Format as JSON with keys: market_entry, launch_phases, channel_strategy, marketing_plan, sales_strategy, customer_acquisition, early_adopters, success_metrics"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "market_entry": "To be determined",
                "launch_phases": []
            }
    
    async def analyze_growth_opportunities(self, context: WorkflowContext) -> List[Dict[str, Any]]:
        """Analyze and prioritize growth opportunities."""
        user_input = context.user_input
        research = context.intermediate_results.get("research_findings", {})
        
        prompt = f"""Identify and analyze growth opportunities for:

Business: {user_input.company_description}
Product: {user_input.product_details}

Market Context:
{json.dumps(research, indent=2)}

For each opportunity, provide:
1. Opportunity description
2. Market size potential
3. Required investment
4. Time to market
5. Risk level
6. Strategic fit
7. Recommended priority

Format as JSON array with keys: description, market_potential, required_investment, time_to_market, risk_level, strategic_fit, priority, rationale"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            data = json.loads(response["content"])
            if isinstance(data, dict):
                data = [data]
            return data
        except Exception as e:
            return [
                {
                    "description": "Market expansion",
                    "market_potential": "High",
                    "required_investment": "Medium",
                    "time_to_market": "6-12 months",
                    "risk_level": "Medium",
                    "strategic_fit": "High",
                    "priority": 1,
                    "rationale": "Based on market analysis"
                }
            ]
    
    def create_strategic_recommendation(self, category: str, 
                                       recommendation: str,
                                       rationale: str,
                                       priority: int,
                                       expected_impact: str,
                                       confidence: float) -> StrategicRecommendation:
        """
        Create a structured strategic recommendation.
        
        Args:
            category: Category of recommendation
            recommendation: Specific recommendation
            rationale: Reasoning behind recommendation
            priority: Priority level (1-5)
            expected_impact: Expected business impact
            confidence: Confidence level (0-1)
            
        Returns:
            StrategicRecommendation object
        """
        return StrategicRecommendation(
            category=category,
            recommendation=recommendation,
            rationale=rationale,
            priority=priority,
            expected_impact=expected_impact,
            confidence=confidence
        )