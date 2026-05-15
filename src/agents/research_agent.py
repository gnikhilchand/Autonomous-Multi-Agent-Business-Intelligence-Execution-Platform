"""
Research Agent - Performs web research and information extraction.
"""
import json
import asyncio
from typing import Dict, List, Optional, Any
from datetime import datetime

from src.agents.base_agent import BaseAgent
from src.models import AgentType, WorkflowContext, ResearchResult


class ResearchAgent(BaseAgent):
    """
    Research Agent that performs market research, competitor analysis,
    and information extraction from various sources.
    """
    
    def __init__(self, agent_id: str = None):
        super().__init__(agent_id, AgentType.RESEARCH)
        
        # Research categories
        self.research_categories = [
            "market_size",
            "competitors",
            "trends",
            "customer_insights",
            "pricing",
            "distribution_channels",
            "regulatory",
            "technology"
        ]
    
    @property
    def system_prompt(self) -> str:
        return """You are an expert Business Research Analyst. Your role is to:
1. Conduct thorough market research based on the given business context
2. Identify and analyze competitors
3. Extract key market trends and insights
4. Provide data-driven findings with sources
5. Highlight opportunities and threats

You should be objective, thorough, and cite sources where possible.
Focus on actionable insights that can inform business strategy."""
    
    async def execute(self, input_data: Dict[str, Any], 
                     context: WorkflowContext) -> Dict[str, Any]:
        """
        Execute research tasks.
        
        Args:
            input_data: Research parameters and focus areas
            context: Current workflow context
            
        Returns:
            Research findings and analysis
        """
        research_focus = input_data.get("focus_areas", [])
        specific_queries = input_data.get("queries", [])
        
        # Run research tasks in parallel
        tasks = []
        
        # Market analysis
        tasks.append(self._research_market(context))
        
        # Competitor analysis
        tasks.append(self._research_competitors(context))
        
        # Industry trends
        tasks.append(self._research_trends(context))
        
        # Customer insights
        tasks.append(self._research_customers(context))
        
        # Run additional specific queries
        for query in specific_queries:
            tasks.append(self._research_specific_query(query, context))
        
        # Execute all research tasks
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Compile research findings
        research_result = await self._compile_research_results(results, context)
        
        # Store in context
        context.intermediate_results["research_findings"] = research_result
        
        # Store to memory
        self.store_to_memory(
            content=f"Research Findings: {json.dumps(research_result)}",
            metadata={"phase": "research", "workflow_id": context.workflow_id},
            workflow_id=context.workflow_id
        )
        
        return research_result
    
    async def _research_market(self, context: WorkflowContext) -> Dict[str, Any]:
        """Research market size and characteristics."""
        user_input = context.user_input
        
        prompt = f"""Research the market for the following business:

Company: {user_input.company_description}
Product: {user_input.product_details}
Target Audience: {user_input.target_audience}

Provide analysis on:
1. Total Addressable Market (TAM)
2. Serviceable Addressable Market (SAM)
3. Market growth rate
4. Key market segments
5. Market dynamics (supply/demand)
6. Entry barriers

Format as JSON with keys: tam, sam, growth_rate, segments, dynamics, entry_barriers, sources"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "findings": ["Market research encountered an error"],
                "sources": []
            }
    
    async def _research_competitors(self, context: WorkflowContext) -> Dict[str, Any]:
        """Research competitor landscape."""
        user_input = context.user_input
        
        prompt = f"""Analyze the competitive landscape for:

Company: {user_input.company_description}
Product: {user_input.product_details}
Target Market: {user_input.target_audience}

Provide:
1. Direct competitors (similar products/services)
2. Indirect competitors (alternative solutions)
3. Potential new entrants
4. Competitive advantages of each
5. Market share estimates
6. Pricing strategies of competitors
7. SWOT analysis of competitive position

Format as JSON with keys: direct_competitors, indirect_competitors, new_entrants, competitive_advantages, market_share, pricing_strategies, swot_analysis, sources"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "competitors": [],
                "sources": []
            }
    
    async def _research_trends(self, context: WorkflowContext) -> Dict[str, Any]:
        """Research industry trends."""
        user_input = context.user_input
        
        prompt = f"""Identify key trends affecting this business:

Company: {user_input.company_description}
Product: {user_input.product_details}
Industry: Based on the company description

Provide analysis on:
1. Technology trends
2. Consumer behavior trends
3. Regulatory trends
4. Economic trends
5. Social/cultural trends
6. Environmental trends
7. Impact assessment (positive/negative/neutral)
8. Trend velocity (emerging/growing/mature/declining)

Format as JSON with keys: technology, consumer_behavior, regulatory, economic, social, environmental, impact_assessment, trend_velocity, sources"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "trends": [],
                "sources": []
            }
    
    async def _research_customers(self, context: WorkflowContext) -> Dict[str, Any]:
        """Research customer insights."""
        user_input = context.user_input
        
        prompt = f"""Analyze the target customers for:

Target Audience: {user_input.target_audience}
Product: {user_input.product_details}

Provide:
1. Customer personas
2. Pain points and needs
3. Buying behavior
4. Decision-making factors
5. Customer journey map
6. Preferred channels
7. Price sensitivity
8. Unmet needs

Format as JSON with keys: personas, pain_points, buying_behavior, decision_factors, customer_journey, preferred_channels, price_sensitivity, unmet_needs, sources"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "error": str(e),
                "insights": [],
                "sources": []
            }
    
    async def _research_specific_query(self, query: str, 
                                       context: WorkflowContext) -> Dict[str, Any]:
        """Research a specific query."""
        prompt = f"""Research the following query in the context of this business:

Business: {context.user_input.company_description}
Product: {context.user_input.product_details}

Query: {query}

Provide comprehensive findings with sources.

Format as JSON with keys: query, findings, sources, confidence_score"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            return json.loads(response["content"])
        except Exception as e:
            return {
                "query": query,
                "error": str(e),
                "findings": [],
                "sources": []
            }
    
    async def _compile_research_results(self, results: List[Any], 
                                        context: WorkflowContext) -> Dict[str, Any]:
        """Compile all research results into a comprehensive report."""
        # Separate successful results from errors
        successful_results = [r for r in results if isinstance(r, dict) and "error" not in r]
        error_results = [r for r in results if isinstance(r, dict) and "error" in r]
        
        # Create comprehensive research summary
        prompt = f"""Compile the following research findings into a comprehensive research report:

Research Data:
{json.dumps(successful_results, indent=2)}

Create a structured research report that:
1. Summarizes key findings
2. Identifies patterns and insights
3. Highlights opportunities and threats
4. Provides actionable recommendations
5. Notes any data gaps or uncertainties

Format as JSON with keys: executive_summary, market_analysis, competitor_analysis, trend_analysis, customer_insights, opportunities, threats, data_gaps, confidence_score, sources"""
        
        try:
            response = await self.process(prompt, json_mode=True)
            compiled_report = json.loads(response["content"])
        except Exception as e:
            compiled_report = {
                "executive_summary": "Research compilation encountered an error",
                "market_analysis": {},
                "competitor_analysis": {},
                "trend_analysis": {},
                "customer_insights": {},
                "opportunities": [],
                "threats": [],
                "data_gaps": [],
                "confidence_score": 0.5,
                "sources": [],
                "raw_data": successful_results
            }
        
        # Add metadata
        compiled_report["research_timestamp"] = datetime.now().isoformat()
        compiled_report["research_categories_covered"] = self.research_categories
        compiled_report["errors"] = error_results
        
        return compiled_report
    
    async def research_topic(self, topic: str, 
                            context: WorkflowContext = None) -> ResearchResult:
        """
        Research a specific topic.
        
        Args:
            topic: Topic to research
            context: Optional workflow context
            
        Returns:
            ResearchResult object
        """
        prompt = f"""Conduct thorough research on the following topic:

Topic: {topic}

Provide:
1. Key findings (at least 5)
2. Supporting evidence
3. Sources
4. Confidence level in findings

Format your response as JSON with keys: findings, evidence, sources, confidence_score"""
        
        response = await self.process(prompt, json_mode=True)
        
        try:
            data = json.loads(response["content"])
            return ResearchResult(
                query=topic,
                findings=data.get("findings", []),
                sources=data.get("sources", []),
                confidence_score=data.get("confidence_score", 0.7)
            )
        except json.JSONDecodeError:
            return ResearchResult(
                query=topic,
                findings=[response["content"]],
                sources=[],
                confidence_score=0.5
            )
    
    async def analyze_competitor(self, competitor_name: str,
                                context: WorkflowContext = None) -> Dict[str, Any]:
        """
        Analyze a specific competitor.
        
        Args:
            competitor_name: Name of competitor to analyze
            context: Optional workflow context
            
        Returns:
            Competitor analysis data
        """
        prompt = f"""Conduct a detailed analysis of the competitor: {competitor_name}

Provide:
1. Company overview
2. Products/services offered
3. Market position
4. Strengths and weaknesses
5. Pricing strategy
6. Marketing approach
7. Recent developments
8. Strategic implications

Format as JSON with keys: overview, products, market_position, strengths, weaknesses, pricing, marketing, recent_developments, strategic_implications, sources"""
        
        response = await self.process(prompt, json_mode=True)
        
        try:
            return json.loads(response["content"])
        except json.JSONDecodeError:
            return {
                "overview": response["content"],
                "sources": []
            }