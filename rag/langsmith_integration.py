# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
LangSmith integration for Google ADK agents.

This module provides tracing and observability for ADK agents using LangSmith.
"""

import os
import logging
from typing import Any, Optional
from functools import wraps
import asyncio

logger = logging.getLogger(__name__)

# Check if LangSmith is enabled
LANGSMITH_ENABLED = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"

if LANGSMITH_ENABLED:
    try:
        from langsmith import Client
        from langsmith.run_helpers import traceable

        langsmith_client = Client(
            api_key=os.getenv("LANGSMITH_API_KEY"),
            api_url=os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"),
        )
        logger.info(f"LangSmith tracing enabled for project: {os.getenv('LANGSMITH_PROJECT')}")
    except ImportError:
        logger.warning("LangSmith packages not installed. Tracing disabled.")
        LANGSMITH_ENABLED = False
        traceable = lambda **kwargs: lambda f: f
else:
    logger.info("LangSmith tracing disabled")
    traceable = lambda **kwargs: lambda f: f


def trace_agent_call(name: Optional[str] = None, **trace_kwargs):
    """
    Decorator to trace agent function calls with LangSmith.

    Args:
        name: Optional name for the trace. Defaults to function name.
        **trace_kwargs: Additional arguments to pass to @traceable

    Example:
        ```python
        @trace_agent_call(name="my_agent_query")
        async def query_agent(query: str):
            return await agent.run(query)
        ```
    """
    def decorator(func):
        if not LANGSMITH_ENABLED:
            return func

        # Set default run_type to chain for agent operations
        trace_kwargs.setdefault("run_type", "chain")

        @traceable(name=name or func.__name__, **trace_kwargs)
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            return await func(*args, **kwargs)

        @traceable(name=name or func.__name__, **trace_kwargs)
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        # Return appropriate wrapper based on whether function is async
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator


def log_langsmith_run(run_name: str, inputs: dict, outputs: Any, metadata: Optional[dict] = None):
    """
    Manually log a run to LangSmith.

    Args:
        run_name: Name of the run
        inputs: Input data
        outputs: Output data
        metadata: Optional metadata
    """
    if not LANGSMITH_ENABLED:
        return

    try:
        from langsmith import Client
        client = Client()

        client.create_run(
            name=run_name,
            inputs=inputs,
            outputs={"output": outputs},
            run_type="chain",
            extra=metadata or {},
            project_name=os.getenv("LANGSMITH_PROJECT"),
        )
    except Exception as e:
        logger.warning(f"Failed to log run to LangSmith: {e}")


class LangSmithTracer:
    """
    Context manager for LangSmith tracing.

    Example:
        ```python
        with LangSmithTracer("agent_query", inputs={"query": "What is RAG?"}):
            result = await agent.run("What is RAG?")
        ```
    """

    def __init__(self, name: str, inputs: dict, metadata: Optional[dict] = None):
        self.name = name
        self.inputs = inputs
        self.metadata = metadata or {}
        self.outputs = None

    def __enter__(self):
        if LANGSMITH_ENABLED:
            logger.debug(f"Starting LangSmith trace: {self.name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if LANGSMITH_ENABLED and exc_type is None:
            log_langsmith_run(self.name, self.inputs, self.outputs, self.metadata)

    def set_outputs(self, outputs: Any):
        """Set the outputs for the trace."""
        self.outputs = outputs
