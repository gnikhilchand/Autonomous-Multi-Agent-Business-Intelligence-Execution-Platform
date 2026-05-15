"""
LLM Router - Intelligently routes tasks to appropriate models based on complexity,
cost optimization, and latency requirements.
"""
import os
import tiktoken
from typing import Dict, Any, Optional, List, Callable
from datetime import datetime
import asyncio
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config.settings import settings, Settings
from src.models import AgentLog, TaskStatus


class TokenCounter:
    """Utility class for counting tokens."""
    
    def __init__(self):
        self._encoders = {}
    
    def get_encoder(self, model: str) -> tiktoken.Encoding:
        """Get or create encoder for a model."""
        if model not in self._encoders:
            try:
                self._encoders[model] = tiktoken.encoding_for_model(model)
            except KeyError:
                self._encoders[model] = tiktoken.get_encoding("cl100k_base")
        return self._encoders[model]
    
    def count_tokens(self, text: str, model: str = "gpt-4o-mini") -> int:
        """Count tokens in text for a specific model."""
        encoder = self.get_encoder(model)
        return len(encoder.encode(text))
    
    def estimate_cost(self, input_tokens: int, output_tokens: int, model_name: str) -> float:
        """Estimate cost for a given number of tokens."""
        config = settings.get_model_config(model_name)
        input_cost = (input_tokens / 1000) * config["cost_per_1k_input"]
        output_cost = (output_tokens / 1000) * config["cost_per_1k_output"]
        return input_cost + output_cost


token_counter = TokenCounter()


class LLMRouter:
    """
    Intelligent LLM router that selects the best model for each task
    based on complexity, cost, and latency requirements.
    """
    
    def __init__(self):
        self._clients = {}
        self._cost_tracking = {}
        self._token_tracking = {}
        self._request_history = []
        self._rate_limiter = RateLimiter(
            requests_per_minute=settings.RATE_LIMITS.get("requests_per_minute", 15),
            tokens_per_minute=settings.RATE_LIMITS.get("tokens_per_minute", 40000)
        )
        
    def _get_client(self, provider: str):
        """Get or create LLM client for a provider."""
        if provider not in self._clients:
            if provider == "openai":
                from openai import OpenAI
                self._clients[provider] = OpenAI(api_key=settings.OPENAI_API_KEY)
            elif provider == "anthropic":
                from anthropic import Anthropic
                self._clients[provider] = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
            else:
                raise ValueError(f"Unsupported provider: {provider}")
        return self._clients[provider]
    
    def select_model(self, task_type: str, input_length: int, 
                     complexity: str = "medium", 
                     require_structured_output: bool = False) -> str:
        """
        Select the best model for a given task.
        
        Args:
            task_type: Type of task (summarization, reasoning, extraction, etc.)
            input_length: Length of input in tokens
            complexity: Task complexity (simple, medium, complex)
            require_structured_output: Whether structured output is needed
            
        Returns:
            Model name to use
        """
        # Task type to model mapping
        task_model_map = {
            "summarization": "small",
            "extraction": "small",  # Function-calling model
            "classification": "small",
            "reasoning": "large",
            "strategy": "large",
            "critique": "medium",
            "planning": "medium",
            "creative": "medium",
            "analysis": "medium"
        }
        
        # Default model based on task type
        base_model = task_model_map.get(task_type, "medium")
        
        # Adjust based on complexity
        if complexity == "simple" and base_model != "large":
            return "small"
        elif complexity == "complex":
            return "large"
        
        # Structured output might need specific models
        if require_structured_output and base_model == "small":
            return "small"  # gpt-3.5-turbo supports function calling
        
        return base_model
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type(Exception)
    )
    async def complete(self, 
                      prompt: str, 
                      system_prompt: str = None,
                      model_name: str = None,
                      task_type: str = "general",
                      temperature: float = None,
                      max_tokens: int = None,
                      json_mode: bool = False,
                      **kwargs) -> Dict[str, Any]:
        """
        Complete a prompt using the appropriate model.
        
        Args:
            prompt: User prompt
            system_prompt: System prompt
            model_name: Specific model to use (if None, will be auto-selected)
            task_type: Type of task for auto-selection
            temperature: Model temperature
            max_tokens: Maximum tokens to generate
            json_mode: Whether to request JSON output
            **kwargs: Additional arguments
            
        Returns:
            Response dictionary with content, tokens, cost, etc.
        """
        start_time = datetime.now()
        
        # Auto-select model if not specified
        if not model_name:
            input_tokens = token_counter.count_tokens(prompt)
            model_name = self.select_model(
                task_type=task_type,
                input_length=input_tokens,
                complexity=kwargs.get("complexity", "medium"),
                require_structured_output=json_mode
            )
        
        # Get model configuration
        model_config = settings.get_model_config(model_name)
        model_id = model_config["model"]
        provider = model_config["provider"]
        
        # Apply defaults
        if temperature is None:
            temperature = model_config["temperature"]
        if max_tokens is None:
            max_tokens = model_config["max_tokens"]
        
        # Rate limiting check
        await self._rate_limiter.acquire()
        
        # Get client
        client = self._get_client(provider)
        
        # Build messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Make request based on provider
        if provider == "openai":
            response = await self._complete_openai(
                client, model_id, messages, temperature, max_tokens, json_mode, **kwargs
            )
        elif provider == "anthropic":
            response = await self._complete_anthropic(
                client, model_id, messages, temperature, max_tokens, **kwargs
            )
        else:
            raise ValueError(f"Unsupported provider: {provider}")
        
        # Track metrics
        duration_ms = (datetime.now() - start_time).total_seconds() * 1000
        input_tokens = response.get("usage", {}).get("prompt_tokens", 0)
        output_tokens = response.get("usage", {}).get("completion_tokens", 0)
        cost = token_counter.estimate_cost(input_tokens, output_tokens, model_name)
        
        # Update tracking
        self._update_tracking(model_name, input_tokens, output_tokens, cost, duration_ms)
        
        return {
            "content": response["content"],
            "model": model_name,
            "model_id": model_id,
            "provider": provider,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost": cost,
            "duration_ms": duration_ms,
            "finish_reason": response.get("finish_reason", "stop")
        }
    
    async def _complete_openai(self, client, model: str, messages: List[Dict], 
                               temperature: float, max_tokens: int, 
                               json_mode: bool, **kwargs) -> Dict[str, Any]:
        """Execute OpenAI completion."""
        response_format = {"type": "json_object"} if json_mode else {"type": "text"}
        
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format if json_mode else None,
            **kwargs
        )
        
        return {
            "content": response.choices[0].message.content,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens
            },
            "finish_reason": response.choices[0].finish_reason
        }
    
    async def _complete_anthropic(self, client, model: str, messages: List[Dict],
                                  temperature: float, max_tokens: int, **kwargs) -> Dict[str, Any]:
        """Execute Anthropic completion."""
        # Convert messages format for Anthropic
        system_prompt = ""
        user_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            else:
                user_messages.append(msg)
        
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=user_messages,
            temperature=temperature,
            **kwargs
        )
        
        return {
            "content": response.content[0].text,
            "usage": {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens
            },
            "finish_reason": response.stop_reason
        }
    
    def _update_tracking(self, model_name: str, input_tokens: int, 
                         output_tokens: int, cost: float, duration_ms: float):
        """Update cost and token tracking."""
        if model_name not in self._cost_tracking:
            self._cost_tracking[model_name] = 0.0
            self._token_tracking[model_name] = {"input": 0, "output": 0, "total": 0}
        
        self._cost_tracking[model_name] += cost
        self._token_tracking[model_name]["input"] += input_tokens
        self._token_tracking[model_name]["output"] += output_tokens
        self._token_tracking[model_name]["total"] += input_tokens + output_tokens
        
        self._request_history.append({
            "model": model_name,
            "timestamp": datetime.now(),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
            "duration_ms": duration_ms
        })
    
    def get_cost_report(self) -> Dict[str, Any]:
        """Get current cost and usage report."""
        total_cost = sum(self._cost_tracking.values())
        total_tokens = sum(t["total"] for t in self._token_tracking.values())
        
        return {
            "total_cost": total_cost,
            "total_tokens": total_tokens,
            "by_model": {
                model: {
                    "cost": cost,
                    "tokens": self._token_tracking[model]
                }
                for model, cost in self._cost_tracking.items()
            },
            "request_count": len(self._request_history),
            "avg_cost_per_request": total_cost / max(len(self._request_history), 1)
        }
    
    def reset_tracking(self):
        """Reset all tracking data."""
        self._cost_tracking = {}
        self._token_tracking = {}
        self._request_history = []


class RateLimiter:
    """Rate limiter to prevent API abuse and control costs."""
    
    def __init__(self, requests_per_minute: int = 60, tokens_per_minute: int = 100000):
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self._request_times = []
        self._token_times = []
        self._lock = asyncio.Lock()
    
    async def acquire(self, tokens: int = 1):
        """Acquire permission to make a request."""
        async with self._lock:
            now = datetime.now()
            
            # Clean old entries
            self._request_times = [t for t in self._request_times 
                                   if (now - t).total_seconds() < 60]
            self._token_times = [(t, n) for t, n in self._token_times 
                                if (now - t).total_seconds() < 60]
            
            # Check limits
            if len(self._request_times) >= self.requests_per_minute:
                wait_time = 60 - (now - self._request_times[0]).total_seconds()
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
                    return await self.acquire(tokens)
            
            current_tokens = sum(n for _, n in self._token_times)
            if current_tokens + tokens >= self.tokens_per_minute:
                wait_time = 60 - (now - self._token_times[0][0]).total_seconds()
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
                    return await self.acquire(tokens)
            
            # Record request
            self._request_times.append(now)
            self._token_times.append((now, tokens))


# Global router instance
llm_router = LLMRouter()