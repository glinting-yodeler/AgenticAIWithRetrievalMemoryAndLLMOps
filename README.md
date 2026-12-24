# Agentic AI with Retrieval, Memory, and LLMOps

A progressive collection of **CS4603: Agentic AI with LLMOps** implementations by Muhammad Ibrahim. Four programming assignments build a chat client, retrieval pipelines, a memory enabled agent, and a document analyst deployed through Databricks. The extra credit extends that analyst with structured data tools, evaluation, and observability.

## What is here

| Stage | Implementation | Key pieces |
| --- | --- | --- |
| [PA1: Chat and prompting](pa1-chat-and-prompting/) | Chat client with history and token budgeting; prompt ablations, strategy comparisons, tool calling, and failure analysis | `chat/`, `tools/`, `prompts/`, notebooks and written analysis |
| [PA2: Retrieval and RAG](pa2-retrieval-and-rag/) | Document splitting, vector storage, query transformation, routing, and retrieval chains | `rag/`, evaluation queries, four notebooks |
| [PA3: Memory agent](pa3-memory-agent/) | Tool using agent and chat interface with session and persistent memory | `agent/`, `scripts/`, notebook and app entry point |
| [PA4: Document analyst](pa4-document-analyst/) | LangGraph planner, supervisor, retrieval agent, and synthesizer with MCP tools; model deployment and Python SDK | `agent/`, `rag/`, `tools/`, `deployment/`, `client/`, tests and analysis |
| [Extra credit: Evaluation and tools](extra-credit-evaluation-and-tools/) | Unity Catalog functions, Genie structured queries, multi endpoint agent, evaluation runner, prompts, guardrails, and tracing | `uc_tools/`, `genie/`, `agent/`, `eval/`, `bonus/` and write-up |

The PA4 document analyst routes a question through planning and supervision to retrieval or tool use, then synthesizes a response. The extra credit adds structured data paths and compares evaluation runs. Each stage is a separate course submission, so shared code can appear in more than one stage; start in the relevant folder rather than installing the entire collection as one package.

## Explore or run

1. Read the notebooks and the [PA1 analysis](pa1-chat-and-prompting/ANALYSIS.md), [PA4 analysis](pa4-document-analyst/STUDENT_ANALYSIS.md), and [extra credit write-up](extra-credit-evaluation-and-tools/writeup.md).
2. For a stage you want to run, create a Python environment in that stage and install its `requirements.txt` or `pyproject.toml` dependencies. PA3 and PA4 were developed for Databricks services; PA2 also uses a local pgvector option.
3. Configure your own model provider, Databricks workspace, database, and credentials through environment variables. The repository contains no usable credentials. External services, endpoint registration, and source documents must be provisioned in your own environment.

The notebooks are preserved as source and analysis with saved execution outputs removed. Third party papers, generated screenshots, compiled caches, and the submission's real `.env` are excluded. Some links in the original analysis referenced account-specific evidence that is not published here. Deployment scripts and tests are provided for review; they are not claimed to run without the course's cloud infrastructure.
