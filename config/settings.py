"""
Configuration settings for the Autonomous Multi-Agent Business Intelligence Platform.
"""
import os
from dotenv import load_dotenv
from typing import Optional, Dict, Any

load_dotenv()

class Settings:
    """Main configuration class."""
    
    # API Keys
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    
    # LLM Model Configuration
    MODELS: Dict[str, Dict[str, Any]] = {
        "small": {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "max_tokens": 1000,
            "temperature": 0.3,
            "cost_per_1k_input": 0.00015,
            "cost_per_1k_output": 0.0006
        },
        "medium": {
            "provider": "openai", 
            "model": "gpt-4o",
            "max_tokens": 4000,
            "temperature": 0.5,
            "cost_per_1k_input": 0.005,
            "cost_per_1k_output": 0.015
        },
        "large": {
            "provider": "openai",
            "model": "gpt-4o",
            "max_tokens": 8000,
            "temperature": 0.7,
            "cost_per_1k_input": 0.005,
            "cost_per_1k_output": 0.015
        },
        "claude": {
            "provider": "anthropic",
            "model": "claude-3-opus-20240229",
            "max_tokens": 4000,
            "temperature": 0.5,
            "cost_per_1k_input": 0.015,
            "cost_per_1k_output": 0.075
        },
        "embedding": {
            "provider": "openai",
            "model": "text-embedding-3-small",
            "dimensions": 1536
        }
    }
    
    # Vector Database Configuration
    VECTOR_DB: Dict[str, Any] = {
        "type": "chroma",  # Options: chroma, qdrant, weaviate, pinecone
        "persist_directory": "./data/vector_store",
        "collection_name": "business_intelligence_memory"
    }

    # Hybrid Retrieval & Cross-Encoder Reranking Configuration
    RETRIEVAL: Dict[str, Any] = {
        "mode": os.getenv("RETRIEVAL_MODE", "hybrid"),  # hybrid, dense, bm25
        "rrf_k": int(os.getenv("RRF_K", 60)),
        "dense_weight": float(os.getenv("RRF_DENSE_WEIGHT", 0.5)),
        "bm25_weight": float(os.getenv("RRF_BM25_WEIGHT", 0.5)),
        "candidate_multiplier": int(os.getenv("RETRIEVAL_CANDIDATE_MULTIPLIER", 3)),
        "enable_reranker": os.getenv("ENABLE_RERANKER", "false").lower() == "true",
        "reranker_model": os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        "reranker_top_k": int(os.getenv("RERANKER_TOP_K", 5)),
    }

    # Model Context Protocol (MCP) Configuration
    MCP: Dict[str, Any] = {
        "transport": os.getenv("MCP_TRANSPORT", "inprocess"),  # inprocess, stdio, standalone
        "max_rows": int(os.getenv("MCP_MAX_ROWS", 50)),
        "server_module": "mcp_server.bi_tools",
    }
    
    # Redis Configuration for Async Processing
    REDIS: Dict[str, Any] = {
        "host": os.getenv("REDIS_HOST", "localhost"),
        "port": int(os.getenv("REDIS_PORT", 6379)),
        "db": int(os.getenv("REDIS_DB", 0)),
        "password": os.getenv("REDIS_PASSWORD", None)
    }
    
    # Celery Configuration
    CELERY: Dict[str, Any] = {
        "broker_url": f"redis://{REDIS['host']}:{REDIS['port']}/{REDIS['db']}",
        "result_backend": f"redis://{REDIS['host']}:{REDIS['port']}/{REDIS['db']}",
        "task_serializer": "json",
        "result_serializer": "json",
        "accept_content": ["json"],
        "timezone": "Asia/Kolkata",
        "enable_utc": True
    }
    
    # Rate Limiting
    RATE_LIMITS: Dict[str, int] = {
        "requests_per_minute": 60,
        "tokens_per_minute": 100000,
        "max_concurrent_agents": 5
    }
    
    # Security Settings
    SECURITY: Dict[str, Any] = {
        "max_prompt_length": 50000,
        "allowed_domains": ["*"],
        "jwt_secret_key": os.getenv("JWT_SECRET_KEY", "your-secret-key-change-in-production"),
        "prompt_injection_detection": True,
        "max_agent_iterations": 10,  # Prevent infinite loops
        "cost_limit_per_session": 10.0  # USD
    }
    
    # Observability Settings
    OBSERVABILITY: Dict[str, Any] = {
        "langsmith_enabled": os.getenv("LANGSMITH_ENABLED", "false").lower() == "true",
        "langsmith_api_key": os.getenv("LANGSMITH_API_KEY", ""),
        "langsmith_project": os.getenv("LANGSMITH_PROJECT", "business-intelligence-platform"),
        "langfuse_enabled": os.getenv("LANGFUSE_ENABLED", "false").lower() == "true",
        "langfuse_public_key": os.getenv("LANGFUSE_PUBLIC_KEY", ""),
        "langfuse_secret_key": os.getenv("LANGFUSE_SECRET_KEY", ""),
        "langfuse_host": os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        "opentelemetry_enabled": os.getenv("OTEL_ENABLED", "true").lower() == "true",
        "otel_exporter_otlp_endpoint": os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", ""),
        "prometheus_port": 9090,
    }
    
    # Agent Configuration
    AGENTS: Dict[str, Dict[str, Any]] = {
        "orchestrator": {
            "model": "medium",
            "description": "Controls workflow and delegation between agents"
        },
        "research": {
            "model": "medium",
            "description": "Performs web research and information extraction"
        },
        "strategy": {
            "model": "large",
            "description": "Generates business recommendations and strategy"
        },
        "critic": {
            "model": "medium",
            "description": "Reviews for hallucinations, logic gaps, and weak reasoning"
        },
        "planner": {
            "model": "medium",
            "description": "Converts strategy into execution tasks"
        },
        "memory": {
            "model": "small",
            "description": "Manages context storage and retrieval"
        },
        "qa": {
            "model": "small",
            "description": "Validates completeness and structure of outputs"
        }
    }
    
    # Workflow Configuration
    WORKFLOW: Dict[str, Any] = {
        "max_retries": 3,
        "retry_delay": 2,  # seconds
        "timeout_per_agent": 300,  # seconds
        "parallel_execution": True
    }
    
    @classmethod
    def validate(cls) -> bool:
        """Validate that required configuration is present."""
        if not cls.OPENAI_API_KEY:
            print("Warning: OPENAI_API_KEY not set. Some features may not work.")
            return False
        return True
    
    @classmethod
    def get_model_config(cls, model_name: str) -> Dict[str, Any]:
        """Get configuration for a specific model."""
        return cls.MODELS.get(model_name, cls.MODELS["small"])
    
    @classmethod
    def get_agent_config(cls, agent_name: str) -> Dict[str, Any]:
        """Get configuration for a specific agent."""
        return cls.AGENTS.get(agent_name, cls.AGENTS["orchestrator"])

# Global settings instance
settings = Settings()