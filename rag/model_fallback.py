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
Model fallback system for handling rate limiting and resource exhaustion.

This module provides automatic fallback between Gemini models when encountering
429 (Too Many Requests) or 503 (Service Unavailable) errors.
"""

import logging
import time
from typing import Any, Callable, List, Optional
from google.api_core.exceptions import ResourceExhausted, ServiceUnavailable, TooManyRequests
from google.adk.agents import Agent

logger = logging.getLogger(__name__)


class ModelFallbackManager:
    """
    Manages automatic fallback between multiple Gemini models.

    When a model encounters rate limiting (429) or resource exhaustion,
    automatically retries with the next available model in the fallback chain.

    Default fallback order:
    1. gemini-2.5-flash (fastest, most recent)
    2. gemini-2.5-flash-lite (lighter version)
    3. gemini-2.0-flash-001 (previous stable)
    4. gemini-1.5-flash (older stable)
    """

    DEFAULT_MODELS = [
        'gemini-2.5-flash',
        'gemini-2.5-flash-lite',
        'gemini-2.0-flash-001',
        'gemini-1.5-flash',
    ]

    def __init__(
        self,
        models: Optional[List[str]] = None,
        retry_delay: float = 1.0,
        max_retries_per_model: int = 2,
    ):
        """
        Initialize the fallback manager.

        Args:
            models: List of model names to try in order. If None, uses DEFAULT_MODELS.
            retry_delay: Delay in seconds between retries.
            max_retries_per_model: Maximum number of retries per model before moving to next.
        """
        self.models = models or self.DEFAULT_MODELS
        self.retry_delay = retry_delay
        self.max_retries_per_model = max_retries_per_model

        logger.info(f"ModelFallbackManager initialized with models: {self.models}")

    def _is_retriable_error(self, error: Exception) -> bool:
        """
        Check if an error is retriable (rate limit or resource exhaustion).

        Args:
            error: The exception to check.

        Returns:
            True if the error should trigger a fallback, False otherwise.
        """
        # Check for specific Google API exceptions
        if isinstance(error, (ResourceExhausted, ServiceUnavailable, TooManyRequests)):
            return True

        # Check for error messages indicating rate limiting
        error_msg = str(error).lower()
        rate_limit_indicators = [
            '429',
            'too many requests',
            'rate limit',
            'quota exceeded',
            'resource exhausted',
            '503',
            'service unavailable',
        ]

        return any(indicator in error_msg for indicator in rate_limit_indicators)

    def create_agent_with_fallback(
        self,
        name: str,
        instruction: str,
        tools: List[Any],
        **kwargs
    ) -> Agent:
        """
        Create an Agent with automatic model fallback.

        Args:
            name: Agent name.
            instruction: Agent instruction/prompt.
            tools: List of tools for the agent.
            **kwargs: Additional arguments to pass to Agent constructor.

        Returns:
            An Agent instance configured with the primary model.

        Note:
            The returned agent uses the first model in the fallback chain.
            For dynamic fallback during execution, use execute_with_fallback().
        """
        primary_model = self.models[0]
        logger.info(f"Creating agent with primary model: {primary_model}")

        agent = Agent(
            model=primary_model,
            name=name,
            instruction=instruction,
            tools=tools,
            **kwargs
        )

        return agent

    def execute_with_fallback(
        self,
        execute_fn: Callable,
        *args,
        **kwargs
    ) -> Any:
        """
        Execute a function with automatic model fallback.

        Useful for direct API calls to GenerativeModel or other model interactions
        that need fallback support.

        Args:
            execute_fn: Function that accepts model_name as first parameter.
            *args: Additional positional arguments to pass to execute_fn.
            **kwargs: Additional keyword arguments to pass to execute_fn.

        Returns:
            The result of execute_fn.

        Raises:
            Exception: If all models fail or a non-retriable error occurs.

        Example:
            ```python
            def generate_with_model(model_name, query):
                model = GenerativeModel(model_name=model_name)
                return model.generate_content(query)

            manager = ModelFallbackManager()
            result = manager.execute_with_fallback(generate_with_model, query="Hello")
            ```
        """
        last_error = None

        for model_idx, model_name in enumerate(self.models):
            for attempt in range(self.max_retries_per_model):
                try:
                    logger.info(
                        f"Attempting with model {model_name} "
                        f"(model {model_idx + 1}/{len(self.models)}, "
                        f"attempt {attempt + 1}/{self.max_retries_per_model})"
                    )

                    result = execute_fn(model_name, *args, **kwargs)

                    if model_idx > 0 or attempt > 0:
                        logger.info(f"Successfully executed with fallback model: {model_name}")

                    return result

                except Exception as e:
                    last_error = e

                    if not self._is_retriable_error(e):
                        logger.error(f"Non-retriable error encountered: {type(e).__name__}: {e}")
                        raise

                    logger.warning(
                        f"Retriable error with model {model_name} "
                        f"(attempt {attempt + 1}/{self.max_retries_per_model}): "
                        f"{type(e).__name__}: {e}"
                    )

                    # If we have more retries for this model, wait and retry
                    if attempt < self.max_retries_per_model - 1:
                        time.sleep(self.retry_delay)
                    # If this was the last retry for this model, move to next model
                    elif model_idx < len(self.models) - 1:
                        logger.info(f"Moving to next fallback model...")
                        time.sleep(self.retry_delay)

        # All models exhausted
        error_msg = (
            f"All {len(self.models)} models exhausted. "
            f"Last error: {type(last_error).__name__}: {last_error}"
        )
        logger.error(error_msg)
        raise RuntimeError(error_msg) from last_error


def create_fallback_agent(
    name: str,
    instruction: str,
    tools: List[Any],
    models: Optional[List[str]] = None,
    **kwargs
) -> tuple[Agent, ModelFallbackManager]:
    """
    Convenience function to create an agent with fallback support.

    Args:
        name: Agent name.
        instruction: Agent instruction/prompt.
        tools: List of tools for the agent.
        models: Optional list of models to use for fallback.
        **kwargs: Additional arguments to pass to Agent constructor.

    Returns:
        A tuple of (Agent, ModelFallbackManager).

    Example:
        ```python
        agent, fallback_manager = create_fallback_agent(
            name='my_agent',
            instruction='You are a helpful assistant',
            tools=[],
        )
        ```
    """
    manager = ModelFallbackManager(models=models)
    agent = manager.create_agent_with_fallback(
        name=name,
        instruction=instruction,
        tools=tools,
        **kwargs
    )
    return agent, manager
