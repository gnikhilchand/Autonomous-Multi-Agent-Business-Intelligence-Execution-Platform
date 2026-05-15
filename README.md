# Autonomous Multi-Agent Business Intelligence & Execution Platform

An AI-powered platform where multiple specialized agents collaborate to understand business problems, research markets, generate strategic recommendations, create execution plans, and validate outputs.

## 🎯 Overview

This platform behaves like a small AI organization with specialized departments:

- **Orchestrator Agent** - Controls workflow and delegation between agents
- **Research Agent** - Performs market research and competitor analysis
- **Strategy Agent** - Generates business recommendations and strategic plans
- **Critic Agent** - Reviews outputs for hallucinations, logic gaps, and weak reasoning
- **Planner Agent** - Converts strategy into actionable execution tasks
- **Memory Agent** - Manages context storage and retrieval using vector DB
- **QA Agent** - Validates completeness and structure of outputs

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Frontend (Streamlit)                     │
│                    Dashboard & Workflow Visualization            │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      FastAPI Backend (REST API)                  │
│                   WebSocket for Real-time Updates                │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Agent Orchestration Engine                    │
│                   State Machine Workflow Control                 │
└─────────────────────────────────────────────────────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
┌───────────────┐       ┌───────────────┐       ┌───────────────┐
│  LLM Router   │       │ Vector Memory │       │   Observability│
│ Cost/Latency  │       │  (ChromaDB)   │       │  (Logging)    │
│ Optimization  │       │  Semantic     │       │  Tracking     │
└───────────────┘       │  Search       │       └───────────────┘
                        └───────────────┘
```

## 📋 Features

### Core Capabilities
- **Multi-Agent Collaboration** - 7 specialized agents working together
- **Intelligent LLM Routing** - Automatically selects optimal model for each task
- **Vector-based Memory** - Persistent context storage with semantic search
- **Async Processing** - Background workflow execution with real-time updates
- **Cost Optimization** - Smart model selection to minimize API costs
- **Quality Assurance** - Built-in critique and validation phases

### Security & Reliability
- Prompt injection detection
- Rate limiting and cost controls
- Retry handling with exponential backoff
- Infinite loop prevention
- Token tracking and budget limits

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- OpenAI API key (or Anthropic API key)
- pip or conda for package management

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd Adam-Finastra-Tech
```

2. **Create virtual environment**
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On Mac/Linux
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**
```bash
cp .env.example .env
# Edit .env and add your API keys
```

5. **Start the backend server**
```bash
# From project root
python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

6. **Start the frontend (in another terminal)**
```bash
streamlit run frontend/app.py --server.port 8501
```

7. **Open your browser**
- Frontend: http://localhost:8501
- API Docs: http://localhost:8000/docs

## 📖 Usage

### Via Web Interface

1. Open the Streamlit dashboard at http://localhost:8501
2. Navigate to "New Analysis"
3. Fill in your business details:
   - Company description
   - Product/service details
   - Target audience
   - Business goals
   - Constraints (optional)
4. Click "Start Analysis"
5. Monitor progress on the "Workflow Status" page
6. View results on the "Results" page when complete

### Via API

```bash
# Start a new workflow
curl -X POST http://localhost:8000/api/v1/workflows \
  -H "Content-Type: application/json" \
  -d '{
    "company_description": "AI-powered fitness app startup",
    "product_details": "Mobile app with personalized workout plans",
    "target_audience": "Working professionals aged 25-45 in India",
    "goals": ["Acquire 100K users in 12 months", "Achieve profitability"],
    "constraints": ["Limited marketing budget"],
    "budget": "$500K",
    "timeline": "12 months"
  }'

# Check workflow status
curl http://localhost:8000/api/v1/workflows/{workflow_id}

# Get results when complete
curl http://localhost:8000/api/v1/workflows/{workflow_id}/result
```

## 🏛️ Project Structure

```
.
├── api/                    # FastAPI backend
│   └── main.py            # API endpoints and WebSocket handlers
├── config/                 # Configuration files
│   └── settings.py        # Application settings
├── frontend/              # Streamlit frontend
│   └── app.py            # Dashboard application
├── src/                   # Core source code
│   ├── agents/           # Agent implementations
│   │   ├── base_agent.py         # Base agent class
│   │   ├── orchestrator_agent.py # Workflow coordinator
│   │   ├── research_agent.py     # Market research
│   │   ├── strategy_agent.py     # Strategy development
│   │   ├── critic_agent.py       # Quality critique
│   │   ├── planner_agent.py      # Execution planning
│   │   ├── memory_agent.py       # Memory management
│   │   └── qa_agent.py           # QA validation
│   ├── models.py         # Pydantic data models
│   ├── llm_router.py     # LLM routing and cost optimization
│   ├── memory.py         # Vector memory with ChromaDB
│   └── orchestrator.py   # Main orchestration engine
├── .env.example          # Environment variables template
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## 🔄 Workflow Phases

1. **Initialization** - Analyze business input and extract requirements
2. **Research** - Market analysis, competitor research, trend identification
3. **Strategy** - Develop strategic recommendations using business frameworks
4. **Critique** - Review strategy for gaps, hallucinations, and feasibility
5. **Planning** - Create detailed execution plan with tasks and timelines
6. **Validation** - QA check for completeness and actionability
7. **Finalization** - Synthesize all outputs into comprehensive report

## 🔧 Configuration

### Model Configuration
Edit `config/settings.py` to customize:
- Model selections (GPT-4, GPT-3.5-turbo, Claude, etc.)
- Temperature and token limits
- Cost tracking parameters

### Agent Configuration
Each agent can be configured with:
- Assigned model (small/medium/large)
- Custom system prompts
- Task-specific parameters

### Memory Configuration
Vector database settings in `src/memory.py`:
- ChromaDB persistence directory
- Collection names
- Search parameters

## 🛡️ Security Features

- **Prompt Injection Detection** - Scans inputs for malicious patterns
- **Rate Limiting** - Prevents API abuse
- **Cost Controls** - Budget limits and spending alerts
- **Token Tracking** - Monitor usage per agent and workflow
- **Data Isolation** - Workflow contexts are properly separated

## 📊 Observability

### Logging
- Structured logging for all agent actions
- Token usage tracking per request
- Cost calculation and reporting
- Error tracking with context

### Metrics Dashboard
Access at `/api/v1/metrics`:
- Agent performance metrics
- Cost breakdown by model
- Memory statistics
- Active workflow count

## 🔌 API Reference

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API information |
| POST | `/api/v1/workflows` | Start new workflow |
| GET | `/api/v1/workflows` | List active workflows |
| GET | `/api/v1/workflows/{id}` | Get workflow status |
| GET | `/api/v1/workflows/{id}/result` | Get workflow results |
| DELETE | `/api/v1/workflows/{id}` | Cancel workflow |
| WS | `/ws/{workflow_id}` | WebSocket for updates |
| GET | `/api/v1/metrics` | System metrics |
| GET | `/api/v1/health` | Health check |

## 🧪 Testing

```bash
# Run tests
pytest tests/

# Test specific module
pytest tests/test_agents.py -v

# With coverage
pytest --cov=src tests/
```

## 🚀 Deployment

### Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8501

CMD ["sh", "-c", "python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 & streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0"]
```

### Production Considerations

1. **Environment Variables** - Use secure secret management
2. **Database** - Use persistent ChromaDB or switch to Qdrant/Pinecone
3. **Redis** - Set up Redis for async task queuing
4. **Monitoring** - Configure LangSmith or OpenTelemetry
5. **SSL** - Use HTTPS with proper certificates
6. **Authentication** - Implement proper JWT authentication

## 📝 License

MIT License - See LICENSE file for details

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📧 Support

For issues and questions:
- GitHub Issues: [Create an issue]
- Email: [Your email]

## 🙏 Acknowledgments

- OpenAI for GPT models
- Anthropic for Claude models
- LangChain community
- ChromaDB team
- Streamlit team

---

Built with ❤️ by the AI Engineering Team