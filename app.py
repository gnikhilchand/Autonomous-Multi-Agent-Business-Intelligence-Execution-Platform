"""
Main entry point for the Autonomous Multi-Agent Business Intelligence Platform.
This script can be used to run the platform directly or as a module.
"""
import asyncio
import argparse
import json
import sys
from datetime import datetime

from config.settings import settings
from src.models import BusinessInput
from src.orchestrator import orchestrator
from src.llm_router import llm_router


async def run_analysis(
    company_description: str,
    product_details: str,
    target_audience: str,
    goals: list,
    constraints: list = None,
    budget: str = None,
    timeline: str = None
):
    """
    Run a complete business intelligence analysis.
    
    Args:
        company_description: Description of the company
        product_details: Details about the product/service
        target_audience: Target audience description
        goals: List of business goals
        constraints: List of constraints (optional)
        budget: Budget information (optional)
        timeline: Timeline information (optional)
    
    Returns:
        Final report dictionary
    """
    # Create business input
    business_input = BusinessInput(
        company_description=company_description,
        product_details=product_details,
        target_audience=target_audience,
        goals=goals,
        constraints=constraints or [],
        budget=budget,
        timeline=timeline
    )
    
    print("🚀 Starting Business Intelligence Analysis...")
    print(f"   Company: {company_description[:50]}...")
    print(f"   Product: {product_details[:50]}...")
    print(f"   Goals: {', '.join(goals)}")
    print()
    
    # Start workflow
    workflow_id = await orchestrator.start_workflow(business_input)
    print(f"✅ Workflow started: {workflow_id}")
    print()
    
    # Wait for completion (polling)
    import time
    while True:
        status = orchestrator.get_workflow_status(workflow_id)
        current_status = status.get("status", "unknown")
        current_phase = status.get("current_phase", "unknown")
        progress = status.get("progress", 0)
        
        print(f"📊 Status: {current_status} | Phase: {current_phase} | Progress: {progress:.0%}")
        
        if current_status in ["completed", "failed", "cancelled"]:
            break
        
        await asyncio.sleep(5)
    
    # Get final result
    if status.get("status") == "completed":
        result = await orchestrator.get_workflow_result(workflow_id)
        
        print()
        print("🎉 Analysis Complete!")
        print()
        print("=" * 60)
        print("EXECUTIVE SUMMARY")
        print("=" * 60)
        print(result.get("executive_summary", "No summary available"))
        print()
        
        # Print cost report
        cost_report = llm_router.get_cost_report()
        print("=" * 60)
        print("COST REPORT")
        print("=" * 60)
        print(f"Total Cost: ${cost_report.get('total_cost', 0):.4f}")
        print(f"Total Tokens: {cost_report.get('total_tokens', 0):,}")
        print(f"Requests: {cost_report.get('request_count', 0)}")
        
        return result
    else:
        print(f"❌ Workflow ended with status: {status.get('status')}")
        return None


def main():
    """Main entry point with CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Autonomous Multi-Agent Business Intelligence Platform"
    )
    
    parser.add_argument(
        "--company", 
        type=str, 
        help="Company description",
        default="An AI-powered fitness app startup"
    )
    parser.add_argument(
        "--product", 
        type=str, 
        help="Product details",
        default="Mobile app with personalized AI workout plans and nutrition guidance"
    )
    parser.add_argument(
        "--audience", 
        type=str, 
        help="Target audience",
        default="Working professionals aged 25-45 in urban India"
    )
    parser.add_argument(
        "--goals", 
        type=str, 
        nargs="+",
        help="Business goals (space-separated)",
        default=["Acquire 100K users in 12 months", "Achieve profitability", "Expand to 5 cities"]
    )
    parser.add_argument(
        "--constraints", 
        type=str, 
        nargs="+",
        help="Constraints (space-separated)",
        default=["Limited marketing budget", "Small team"]
    )
    parser.add_argument(
        "--budget", 
        type=str, 
        help="Budget information",
        default="$500K"
    )
    parser.add_argument(
        "--timeline", 
        type=str, 
        help="Timeline",
        default="12 months"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        help="Output file for full report (JSON)",
        default=None
    )
    
    args = parser.parse_args()
    
    # Validate settings
    if not settings.validate():
        print("⚠️  Warning: OpenAI API key not configured.")
        print("   Set OPENAI_API_KEY environment variable for full functionality.")
        print()
    
    # Run analysis
    result = asyncio.run(run_analysis(
        company_description=args.company,
        product_details=args.product,
        target_audience=args.audience,
        goals=args.goals,
        constraints=args.constraints,
        budget=args.budget,
        timeline=args.timeline
    ))
    
    # Save full report if requested
    if result and args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\n📄 Full report saved to: {args.output}")
    
    return 0 if result else 1


if __name__ == "__main__":
    sys.exit(main())