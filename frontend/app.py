"""
Streamlit Frontend for the Autonomous Multi-Agent Business Intelligence Platform.
Provides an interactive dashboard for workflow management and visualization.
"""
import streamlit as st
import requests
import json
import time
from datetime import datetime
from typing import Dict

# Page configuration
st.set_page_config(
    page_title="Business Intelligence Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
import os
try:
    API_BASE_URL = st.secrets.get("API_BASE_URL", os.getenv("API_BASE_URL", "http://localhost:8000"))
except Exception:
    API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 1.5rem;
        color: white;
        margin: 0.5rem 0;
    }
    .agent-status {
        display: flex;
        align-items: center;
        padding: 0.5rem;
        margin: 0.25rem 0;
        border-radius: 5px;
        background-color: #f3f4f6;
    }
    .status-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 0.5rem;
    }
    .status-pending { background-color: #9ca3af; }
    .status-running { background-color: #3b82f6; animation: pulse 1s infinite; }
    .status-completed { background-color: #10b981; }
    .status-failed { background-color: #ef4444; }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "workflow_id" not in st.session_state:
    st.session_state.workflow_id = None
if "workflow_status" not in st.session_state:
    st.session_state.workflow_status = None
if "workflow_result" not in st.session_state:
    st.session_state.workflow_result = None
if "logs" not in st.session_state:
    st.session_state.logs = []

# Helper functions
def api_request(method: str, endpoint: str, data: Dict = None) -> Dict:
    """Make API request."""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        if method == "GET":
            response = requests.get(url, timeout=30)
        elif method == "POST":
            response = requests.post(url, json=data, timeout=30)
        elif method == "DELETE":
            response = requests.delete(url, timeout=30)
        
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": response.text}
    except Exception as e:
        return {"error": str(e)}

def add_log(message: str, level: str = "info"):
    """Add a log message."""
    st.session_state.logs.append({
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "level": level,
        "message": message
    })

# Header
st.markdown('<h1 class="main-header">🧠 Business Intelligence Platform</h1>', unsafe_allow_html=True)
st.markdown("### Autonomous Multi-Agent AI for Strategic Business Analysis")

# Sidebar
with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Go to",
        ["New Analysis", "Workflow Status", "Results", "Metrics", "Settings"],
        label_visibility="collapsed"
    )
    
    st.divider()
    
    # Quick stats
    st.subheader("Quick Stats")
    health = api_request("GET", "/api/v1/health")
    if "status" in health:
        st.success(f"System: {health['status'].upper()}")
    else:
        st.error("System: Offline")
    
    metrics = api_request("GET", "/api/v1/metrics")
    if "active_workflows" in metrics:
        st.metric("Active Workflows", metrics["active_workflows"])

# Page: New Analysis
if page == "New Analysis":
    st.header("Start New Business Analysis")
    st.markdown("Enter your business details to generate a comprehensive strategic analysis.")
    
    with st.form("business_input_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            company_desc = st.text_area(
                "Company Description",
                placeholder="Describe your company, its mission, and current state...",
                height=150
            )
            product_details = st.text_area(
                "Product/Service Details",
                placeholder="Describe your product or service...",
                height=150
            )
        
        with col2:
            target_audience = st.text_area(
                "Target Audience",
                placeholder="Describe your target customers...",
                height=150
            )
            goals = st.text_area(
                "Business Goals",
                placeholder="Enter each goal on a new line...",
                height=150
            )
        
        col3, col4 = st.columns(2)
        with col3:
            constraints = st.text_area(
                "Constraints (Optional)",
                placeholder="Budget, time, or resource constraints...",
                height=100
            )
            budget = st.text_input("Budget (Optional)", placeholder="e.g., $500K")
        
        with col4:
            timeline = st.text_input("Timeline (Optional)", placeholder="e.g., 12 months")
        
        submitted = st.form_submit_button("🚀 Start Analysis", use_container_width=True, type="primary")
        
        if submitted:
            if not all([company_desc, product_details, target_audience, goals]):
                st.error("Please fill in all required fields.")
            else:
                # Prepare request
                request_data = {
                    "company_description": company_desc,
                    "product_details": product_details,
                    "target_audience": target_audience,
                    "goals": [g.strip() for g in goals.split("\n") if g.strip()],
                    "constraints": [c.strip() for c in constraints.split("\n") if c.strip()],
                    "budget": budget if budget else None,
                    "timeline": timeline if timeline else None
                }
                
                # Start workflow
                with st.spinner("Starting analysis workflow..."):
                    result = api_request("POST", "/api/v1/workflows", request_data)
                
                if "workflow_id" in result:
                    st.session_state.workflow_id = result["workflow_id"]
                    st.success(f"✅ Workflow started! ID: {result['workflow_id']}")
                    add_log(f"Workflow started: {result['workflow_id']}")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error(f"Failed to start workflow: {result.get('error', 'Unknown error')}")

# Page: Workflow Status
elif page == "Workflow Status":
    st.header("Workflow Status")
    
    if not st.session_state.workflow_id:
        st.info("No active workflow. Start a new analysis to begin.")
    else:
        # Get workflow status
        status = api_request("GET", f"/api/v1/workflows/{st.session_state.workflow_id}")
        
        if "error" not in status:
            st.session_state.workflow_status = status
            
            # Progress bar
            st.subheader("Progress")
            progress = status.get("progress", 0)
            st.progress(progress)
            st.caption(f"{int(progress * 100)}% Complete")
            
            # Status indicators
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Status", status.get("status", "Unknown"))
            with col2:
                st.metric("Phase", status.get("current_phase", "Unknown").replace("_", " ").title())
            with col3:
                st.metric("Created", status.get("created_at", "")[:19])
            with col4:
                st.metric("Updated", status.get("updated_at", "")[:19])
            
            # Agent Status
            st.subheader("Agent Status")
            agent_states = status.get("agent_states", {})
            
            for agent_name, agent_info in agent_states.items():
                status_value = agent_info.get("status", "unknown")
                status_class = f"status-{status_value}"
                
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.markdown(
                        f'<div class="agent-status">'
                        f'<div class="status-dot {status_class}"></div>'
                        f'{agent_name.title()}'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                with col2:
                    st.caption(f"Status: {status_value}")
            
            # Results available
            results = status.get("results_available", [])
            if results:
                st.subheader("Available Results")
                for result in results:
                    st.markdown(f"✅ {result.replace('_', ' ').title()}")
            
            # Auto-refresh
            if status.get("status") in ["running", "initiated"]:
                st.caption("Auto-refreshing in 5 seconds...")
                time.sleep(5)
                st.rerun()
        else:
            st.error(f"Error: {status.get('error', 'Unknown error')}")

# Page: Results
elif page == "Results":
    st.header("Analysis Results")
    
    if not st.session_state.workflow_id:
        st.info("No workflow results available. Start a new analysis first.")
    else:
        # Check if workflow is complete
        status = st.session_state.workflow_status or api_request(
            "GET", f"/api/v1/workflows/{st.session_state.workflow_id}"
        )
        
        if status.get("status") == "completed":
            # Get results
            if not st.session_state.workflow_result:
                with st.spinner("Loading results..."):
                    result = api_request("GET", f"/api/v1/workflows/{st.session_state.workflow_id}/result")
                    if "error" not in result:
                        st.session_state.workflow_result = result
            
            if st.session_state.workflow_result:
                result = st.session_state.workflow_result
                
                # Executive Summary
                st.subheader("📋 Executive Summary")
                st.write(result.get("executive_summary", "No summary available"))
                
                # Tabs for different sections
                tab1, tab2, tab3, tab4, tab5 = st.tabs([
                    "Market Research", "Strategy", "Execution Plan", "QA Validation", "Full Report"
                ])
                
                with tab1:
                    st.subheader("Market Research")
                    research = result.get("market_research", {})
                    if research:
                        st.text(json.dumps(research, indent=2, default=str))
                    else:
                        st.info("No research data available")
                
                with tab2:
                    st.subheader("Strategic Recommendations")
                    strategy = result.get("strategic_recommendations", {})
                    if strategy:
                        recommendations = strategy.get("recommendations", [])
                        if recommendations:
                            for i, rec in enumerate(recommendations, 1):
                                with st.expander(f"Recommendation {i}: {rec.get('category', 'General')}"):
                                    st.write(f"**Action:** {rec.get('recommendation', 'N/A')}")
                                    st.write(f"**Rationale:** {rec.get('rationale', 'N/A')}")
                                    st.write(f"**Priority:** {rec.get('priority', 'N/A')}")
                                    st.write(f"**Expected Impact:** {rec.get('expected_impact', 'N/A')}")
                        else:
                            st.text(json.dumps(strategy, indent=2, default=str))
                    else:
                        st.info("No strategy data available")
                
                with tab3:
                    st.subheader("Execution Plan")
                    plan = result.get("execution_plan", {})
                    if plan:
                        st.text(json.dumps(plan, indent=2, default=str))
                    else:
                        st.info("No execution plan available")
                
                with tab4:
                    st.subheader("QA Validation")
                    qa = result.get("qa_validation", {})
                    if qa:
                        score = qa.get("score", 0)
                        st.metric("Quality Score", f"{score}/100")
                        
                        if qa.get("passed", False):
                            st.success("✅ Validation Passed")
                        else:
                            st.warning("⚠️ Validation Needs Review")
                        
                        st.text(json.dumps(qa, indent=2, default=str))
                    else:
                        st.info("No QA data available")
                
                with tab5:
                    st.subheader("Full Report (JSON)")
                    st.text(json.dumps(result, indent=2, default=str))
                
                # Download button
                st.download_button(
                    label="📥 Download Report",
                    data=json.dumps(result, indent=2),
                    file_name=f"business_analysis_{st.session_state.workflow_id}.json",
                    mime="application/json"
                )
        else:
            st.warning("Workflow is not yet complete. Check the status page for progress.")
            st.write(f"Current Status: {status.get('status', 'Unknown')}")

# Page: Metrics
elif page == "Metrics":
    st.header("System Metrics & Observability")
    
    metrics = api_request("GET", "/api/v1/metrics")
    
    if "error" not in metrics:
        # Cost & Usage metrics
        col1, col2, col3, col4 = st.columns(4)
        cost_report = metrics.get("cost_report", {})
        obs = metrics.get("observability", {})
        
        with col1:
            st.metric(
                "Total Cost",
                f"${cost_report.get('total_cost', 0):.4f}"
            )
        
        with col2:
            st.metric(
                "Total Tokens",
                f"{cost_report.get('total_tokens', 0):,}"
            )
        
        with col3:
            st.metric(
                "LLM Requests",
                cost_report.get("request_count", 0)
            )

        with col4:
            st.metric(
                "Guardrail Blocks",
                obs.get("guardrail_block_count", 0)
            )

        # 2027 Observability & Latency Telemetry
        st.subheader("Observability Telemetry (OTel / Langfuse)")
        ocol1, ocol2, ocol3, ocol4 = st.columns(4)
        with ocol1:
            st.metric("Traced Requests", obs.get("total_requests", 0))
        with ocol2:
            st.metric("p50 Latency", f"{obs.get('p50_latency_ms', 0):.1f} ms")
        with ocol3:
            st.metric("p95 Latency", f"{obs.get('p95_latency_ms', 0):.1f} ms")
        with ocol4:
            st.metric("Langfuse", "Active" if obs.get("langfuse_active") else "Local OTel")

        # Agent metrics
        st.subheader("Agent Performance")
        agent_metrics = metrics.get("agent_metrics", {})
        
        for agent_name, agent_data in agent_metrics.items():
            with st.expander(f"{agent_name.title()} Metrics"):
                agent_metrics_data = agent_data.get("metrics", {})
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Tasks Completed", agent_metrics_data.get("tasks_completed", 0))
                    st.metric("Tasks Failed", agent_metrics_data.get("tasks_failed", 0))
                with col2:
                    st.metric("Tokens Used", agent_metrics_data.get("total_tokens_used", 0))
                    st.metric("Cost", f"${agent_metrics_data.get('total_cost', 0):.4f}")
        
        # Memory stats
        st.subheader("Memory & Hybrid Retrieval Statistics")
        memory_stats = metrics.get("memory_stats", {})
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        with mcol1:
            st.metric("Chroma Entries", memory_stats.get("total_entries", 0))
        with mcol2:
            st.metric("BM25 Entries", memory_stats.get("bm25_entries", 0))
        with mcol3:
            st.metric("Retrieval Mode", str(memory_stats.get("retrieval_mode", "hybrid")).upper())
        with mcol4:
            st.metric("Reranker", "Enabled" if memory_stats.get("reranker_enabled") else "Disabled")

        last_ret = memory_stats.get("last_retrieval_metrics") or {}
        if last_ret:
            st.caption(
                f"Last Retrieval: mode={last_ret.get('mode')} | "
                f"latency={last_ret.get('latency_ms', 0)} ms | "
                f"dense={last_ret.get('dense_candidates', 0)} | "
                f"bm25={last_ret.get('bm25_candidates', 0)}"
            )
    else:
        st.error(f"Failed to load metrics: {metrics.get('error', 'Unknown error')}")

# Page: Settings
elif page == "Settings":
    st.header("Settings")
    
    st.subheader("API Configuration")
    st.text_input("API Base URL", value=API_BASE_URL, key="api_url")
    
    st.subheader("System Information")
    st.write("**Platform Version:** 1.0.0")
    st.write("**Python Version:** 3.11+")
    st.write(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    st.divider()
    
    # Reset options
    st.subheader("Reset Options")
    if st.button("Clear Current Workflow", use_container_width=True):
        st.session_state.workflow_id = None
        st.session_state.workflow_status = None
        st.session_state.workflow_result = None
        st.session_state.logs = []
        st.rerun()
    
    if st.button("Clear All Logs", use_container_width=True):
        st.session_state.logs = []
        st.rerun()

# Footer
st.divider()
st.caption("Autonomous Multi-Agent Business Intelligence Platform v1.0.0 | Built with Streamlit & FastAPI")