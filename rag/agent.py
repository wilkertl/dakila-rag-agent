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

import os
import logging

from google.adk.agents import Agent
from google.adk.tools.retrieval.vertex_ai_rag_retrieval import VertexAiRagRetrieval
from vertexai.preview import rag

from dotenv import load_dotenv
from .prompts import return_instructions_root
from .model_fallback import create_fallback_agent, ModelFallbackManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

load_dotenv()

# Initialize LangSmith integration for tracing (if enabled)
from . import langsmith_integration

# Build tools list conditionally based on RAG_CORPUS availability
tools = []
rag_corpus = os.environ.get("RAG_CORPUS")

if rag_corpus:
    ask_vertex_retrieval = VertexAiRagRetrieval(
        name='retrieve_rag_documentation',
        description=(
            'Use this tool to retrieve documentation and reference materials for the question from the RAG corpus,'
        ),
        rag_resources=[
            rag.RagResource(
                rag_corpus=rag_corpus
            )
        ],
        similarity_top_k=10,
        vector_distance_threshold=0.6,
    )
    tools.append(ask_vertex_retrieval)

# Create agent with automatic model fallback for rate limiting (429 errors)
# Fallback order: gemini-2.5-flash -> gemini-2.5-flash-lite -> gemini-2.0-flash-001 -> gemini-1.5-flash
root_agent, fallback_manager = create_fallback_agent(
    name='ask_rag_agent',
    instruction=return_instructions_root(),
    tools=tools,
)

# Alternative: Create agent without fallback (legacy behavior)
# root_agent = Agent(
#     model='gemini-2.0-flash-001',
#     name='ask_rag_agent',
#     instruction=return_instructions_root(),
#     tools=tools,
# )
