# CS4603 PA4 — Document Analyst (Student Submission)

> This is your **submission file**. `README.md` is the assignment spec — this document is where you write up your work.
>
> - Document how to set up, run, and deploy your Document Analyst so a TA can reproduce your results.
> - **Answer every ANALYSIS QUESTION** from the assignment in the sections below.
> - Replace every `TODO` before submitting.
> - Keep it self-contained: a reader should be able to follow this file top-to-bottom —
>   setup → ingest → run → deploy → results — without opening the assignment spec.

## Setup

```bash
uv sync
cp .env.example .env   # then fill in your values
```

## Running locally

I created the local environment from the repository root with:

```powershell
uv sync --extra dev
uv run python -m ipykernel install --user --name pa4-document-analyst --display-name "Python (PA4)"
```

I copied `.env.example` to `.env` and configured the Databricks host/token,
chat-model endpoint, embedding endpoint, Unity Catalog names, and Vector Search
resource names. The local notebook kernel is the project interpreter at
`C:\uniii\llmopspa4efn\.venv\Scripts\python.exe`.

I uploaded `data/annual_report.pdf` to
`/Volumes/workspace/default/pa4/annual_report.pdf`. The current Databricks run
used `REBUILD_TABLES=False` and validated the existing
`workspace.default.ibrahim_analyst_chunks` table. The table passed checks for
the required `chunk_id`, `chunk_to_retrieve`, `chunk_to_embed`, `source`, and
`page` columns. The STANDARD endpoint `ibrahim-vs-endpoint` and TRIGGERED Delta
Sync index `workspace.default.ibrahim_analyst_index` were READY, used `chunk_id`
as the primary key, `chunk_to_retrieve` as the managed embedding source, and
`databricks-gte-large-en` as the embedding model. The direct similarity-search
assertions also passed. To reproduce ingestion from the uploaded PDF, set
`REBUILD_TABLES=True` and rerun the Part 0 ingestion cell on Databricks; that
branch parses with `ai_parse_document`, chunks with `ai_prep_search`, enables
Change Data Feed, and synchronizes the index. For normal later runs I leave the
switch `False` so validation does not replace the existing tables.

For local development, I select the **Python (PA4)** kernel and run the Part 1
cells in `pa4.ipynb` from top to bottom. `build_graph()` uses the configured
Databricks Vector Search retriever and starts the provided MCP server over
stdio. The saved notebook contains the graph visualization and these results:

| Query | Result |
|---|---|
| "What was the net income in 2023?" | JPY 1,107 billion `[source: annual_report.pdf, p.2]` |
| "What is 15% of 2.4 billion?" | 360 million |
| "What was the revenue in 2023, and what would a 10% increase look like?" | JPY 16,910 billion `[source: annual_report.pdf, p.4]`; after the increase, JPY 18,601 billion |

The combined-query trace shows planner → supervisor → RAG agent → supervisor →
MCP tools → supervisor → synthesizer. The offline validation command is:

```powershell
uv run python -m pytest tests/test_smoke.py -q
```

It completes with two passing tests and does not require Databricks credentials.

## Deployment

I deployed from the repository root with:

```powershell
uv run python deployment/deploy.py
```

The script imports `deployment/agent_model.py` as a models-from-code artifact.
That module validates its serving configuration, constructs the same LangGraph
used locally, connects to the managed Vector Search index, discovers the bundled
MCP tools, and calls `mlflow.models.set_model(graph)`. The deploy script logs the
portable artifact to `/Users/lilzlatty57031@gmail.com/pa4-document-analyst`,
packages the application source and dependencies, and registers it in Unity
Catalog as `workspace.default.ibrahim_document_analyst`.

The successful run created registered model version **7** and updated endpoint
**`ibrahim-document-analyst`**, then waited for `READY`. Its invocation URL is:

```text
https://<your-workspace>.cloud.databricks.com/<resource>
```

Credentials are supplied through endpoint environment variables and Databricks
secret references, not stored in the artifact. The Part 2 notebook cells verify
version 7 and the ready endpoint, make a raw `curl` request, validate the Path A
LangGraph-state response, and exercise all three routing modes. Deployed answers
matched local behavior: JPY 1,107 billion for FY2023 net income with a citation,
360 million for 15% of 2.4 billion, and JPY 18,601 billion after increasing JPY
16,910 billion by 10%. The saved notebook reports 5.42 seconds for retrieval,
5.00 seconds for computation, 8.33 seconds for the combined query, and 6.15
seconds for the warm retrieval repeat.

## Client SDK

`client/sdk.py` provides `DocumentAnalystClient` for downstream Python
applications. It accepts explicit credentials or reads `DATABRICKS_HOST` and
`DATABRICKS_TOKEN`, validates the endpoint's `READY` state, and parses both the
raw LangGraph batch response used by this deployment and standard chat response
shapes. `ask()` returns the final answer as a string. `ask_streaming()` parses
SSE data events and OpenAI-style deltas when available, while accepting one full
JSON answer as the valid fallback for this models-from-code endpoint.

The common request path applies exponential backoff to HTTP 429 and 503 with a
`Retry-After` override, raises a built-in `TimeoutError` containing measured
elapsed time, and converts other HTTP failures to `AnalystClientError` with the
status, server message, and request ID. The offline client tests cover raw-state
parsing, health state, retry delays, timeout reporting, wrapped HTTP errors, SSE
deltas, and the single-response streaming fallback. The live check confirmed
`health_check()`, a cited `ask()` answer, and the one-chunk streaming fallback
against `ibrahim-document-analyst`.

The Part 3 notebook demonstration uses controlled mocked timeout and 503
responses so it is repeatable and does not intentionally disrupt the live
endpoint. It proves a 0.001-second timeout is wrapped clearly, two 503 responses
cause three total attempts with one- and two-second exponential delays, recovery
returns the answer, and an exhausted 503 retains its request ID.

## Bonus A CI/CD

`.github/workflows/deploy.yml` implements the required GitHub Actions pipeline.
Pushes to `main`, pull requests, and manual `workflow_dispatch` events all run a
fresh Ubuntu `lint-and-test` job. It checks out the repository, installs Python
3.12 and `uv`, installs the locked project with its development extra, runs Ruff,
and executes the complete offline pytest suite. The graph smoke test uses fake
LLM, retriever, and MCP dependencies, so pull requests need no Databricks access.

The `deploy` job declares `needs: lint-and-test` and has a branch/event guard, so
it runs only for `main` pushes or a manual run selected on `main`, never for a
pull request or feature branch. It installs dependencies on its fresh runner,
validates configuration without printing secrets, and runs
`deployment/deploy.py`. A final SDK check prints the active Unity Catalog model
version and endpoint state and fails unless the endpoint is `READY`. Workflow
permissions are read-only and concurrent endpoint updates are serialized.

The repository must define GitHub Actions secrets `DATABRICKS_HOST` and
`DATABRICKS_TOKEN`. Non-secret names can be overridden with repository variables
`DATABRICKS_MODEL`, `EMBEDDINGS_ENDPOINT`, `UC_CATALOG`, `UC_SCHEMA`,
`VECTOR_SEARCH_ENDPOINT`, `VECTOR_SEARCH_INDEX`, `SERVING_ENDPOINT_NAME`, and
`SECRET_SCOPE`; defaults match this submission. The exact CI commands passed
locally with 23 tests and no Ruff findings. The submitted end-to-end GitHub
evidence is the successful push-to-`main` run described below; the workflow file
itself shows that pull requests run the lint/test gate without receiving access
to the guarded deployment job.

The public submission repository is
[`glinting-yodeler/LLMOPSPA4`](https://github.com/glinting-yodeler/LLMOPSPA4).
Its [successful Actions run #1](https://github.com/glinting-yodeler/LLMOPSPA4/actions/runs/29535440282)
was triggered by a push to `main` at commit `0ee4eef` and completed with overall
status `Success`: `lint-and-test` passed first, followed by the dependent `deploy`
job. The notebook includes the matching Actions summary screenshot as direct
submission evidence.

## Bonus B Agent Framework deployment

`deployment/deploy_agents.py` implements the alternative Agent Framework path.
It logs the same models-from-code graph and packaged code paths, registers a
separate Unity Catalog model, and calls `databricks.agents.deploy()` with a
separate endpoint name, Small workload, and scale-to-zero enabled. The defaults
are `workspace.default.ibrahim_document_analyst_agents` and
`ibrahim-document-analyst-agents`, so Bonus B cannot overwrite Part 2.

Part 2 intentionally returns raw LangGraph state, but the installed Agent
Framework requires a standard agent response schema for its Review App.
`deployment/agent_chat.py` therefore rebuilds the identical graph and adapts its
`final_answer` to MLflow's `ChatAgentResponse`; internal planning, RAG, MCP, and
synthesis behavior remain unchanged. The portable artifact preflight confirmed
the ChatAgent signature, Linux-safe relative code path, and resource metadata.

The model declares the chat endpoint and Vector Search index through
`DatabricksServingEndpoint` and `DatabricksVectorSearchIndex`, enabling automatic
resource authentication. Only non-secret resource names are passed as runtime
environment variables; neither `DATABRICKS_HOST` nor `DATABRICKS_TOKEN` is put
in the endpoint configuration. When Bonus C is enabled, only the remote MCP OAuth
credential is supplied as a Databricks secret reference.

The script sets a dedicated MLflow experiment for traces and Review App
assessments, waits for the generated endpoint to become `READY`, and prints the
endpoint, Review App, and experiment URLs. It also prints the three required
review questions. A dry run validates configuration without creating resources:

```powershell
uv sync --extra dev --extra agents
uv run python deployment/deploy_agents.py --dry-run
uv run python deployment/deploy_agents.py
```

The dry run and offline Bonus B contract tests pass. The live deployment now
serves Unity Catalog model `workspace.default.ibrahim_document_analyst_agents`
version 7 at endpoint `ibrahim-document-analyst-agents`. A Databricks SDK status
check on July 18, 2026 returned `READY`, `NOT_UPDATING`, 100% traffic to version
7, `workload_size="Small"`, and `scale_to_zero_enabled=true`. The generated
Review App is:

```text
https://<your-workspace>.cloud.databricks.com/<resource>
```

The three required Review App prompts are:

1. `What was the net income in 2023?`
2. `What is 15% of 2.4 billion?`
3. `What was the revenue in 2023, and what would a 10% increase look like?`

The associated MLflow experiment is
`/Users/lilzlatty57031@gmail.com/pa4-document-analyst-agents` (experiment ID
`4470578100767627`). All three interactive Review App queries were submitted and
rated. The Bonus B notebook section includes screenshots of each correct response
with the **Feedback saved** confirmation and records the associated MLflow
experiment location so the saved traces and assessments can be inspected.

## Bonus C standalone MCP deployment and failure experiment

I deployed `deployment/mcp_app/app.py` as the separate Databricks App
`cs4603-mcp-tools`. `databricks apps get cs4603-mcp-tools` reported a successful
deployment and `compute_status=ACTIVE`, and the Agent Framework endpoint receives
the App URL through `MCP_SERVER_URL`. The endpoint configuration passes the MCP
OAuth bearer token as the secret reference
`{{secrets/cs4603-deploy/MCP_SERVER_OAUTH}}`; no token is embedded in source or
model metadata. The Bonus C notebook section includes direct screenshots of the
CLI output showing deployment `SUCCEEDED`, app status `RUNNING`, compute status
`ACTIVE`, and the standalone HTTPS URL. When this URL is configured,
`load_mcp_tools()` selects streamable HTTP and does not configure or start the
stdio subprocess.

I performed the required controlled failure experiment on July 18, 2026:

1. With the App running, the deployed agent answered `Calculate 15% of 2.4
   billion using the calculation tool.` with `3.6e+08`, or 360 million.
2. I ran `databricks apps stop cs4603-mcp-tools` and waited until
   `compute_status=STOPPED` and `app_status=UNAVAILABLE`.
3. The identical deployed-agent request could no longer reach the MCP service
   and raised `TimeoutError` after 91.560 seconds, proving that calculations were
   using the remote App rather than a bundled stdio fallback. The notebook
   includes direct screenshots of both the stopped state and this timeout.
4. In a cleanup step I ran `databricks apps start cs4603-mcp-tools` and verified
   that its state returned to `compute_status=ACTIVE` and `app_status=RUNNING`.

This experiment also demonstrates the main operational tradeoff: separating the
tool service enables independent deployment and scaling, but the agent now needs
bounded network timeouts and must handle the App being unavailable.

## Design decisions

Part 1 uses a plan-and-execute LangGraph rather than one agent with unrestricted
access to every capability. The planner creates a short ordered plan, and the
supervisor sends one step at a time either to the managed Vector Search RAG
agent or to deterministic MCP calculation tools. Each specialist appends a
result and advances `current_step_index`; the supervisor loops until the plan is
complete and then routes to the synthesizer. This keeps routing and intermediate
results visible in the execution trace.

The RAG agent queries the Databricks index directly, so local execution and the
deployed model use the same retrieval path. Retrieved facts retain filename and
page citations. The MCP tools are discovered once when the graph is built and
are invoked synchronously, which follows the assignment's serving-container
constraint. Dependencies are injected into `build_graph()` so the same graph
can be tested offline with a fake LLM, retriever, and tool. Retrieval failures,
empty results, malformed plans, invalid routing output, missing tool calls, and
partial step failures all have explicit fallback behavior instead of crashing
the graph.

---

## Analysis Questions

> Answer in your own words. Each question is copied from the assignment so you don't have to flip back.

### Task 1.2 — Planner
1. What happens when the planner produces steps that depend on each other (e.g., step 3 needs the result of step 1)? How does your architecture handle this?
   - The plan is executed sequentially using `current_step_index`, so a dependent step cannot run before the earlier step has completed. Every specialist appends its output to `step_results`. When a later RAG or MCP step runs, it receives the numbered prior results in its prompt. For example, the combined notebook query first retrieves the FY2023 revenue as JPY 16,910 billion; the MCP step then sees that result and calculates `16910 * 1.10 = 18601`. The supervisor returns to the next step only after the current specialist has stored its result.
2. Would a replanning step after each execution improve or hurt performance for this use case? Justify with an example.
   - Replanning after every successful step would usually hurt this application because the annual-report questions have short plans of two to five steps. It would add another model call per step, increase latency and cost, and could unnecessarily change a plan that is already correct. In the revenue-plus-growth example, the original two-step plan remains valid after retrieving the revenue, so replanning adds no value. Selective replanning would still be useful after an explicit failure such as `not found in documents`, because the planner could rewrite an overly vague retrieval step or choose a different sequence. I would therefore replan only on a failed or unusable result, with a retry limit, rather than after every execution.

### Task 1.3 — Supervisor
1. Your supervisor makes a routing decision per step. What is the failure mode if it misroutes? How would you detect and recover from a misroute?
   - If a calculation is sent to the RAG agent, retrieval may return unrelated text or `not found in documents`; if a document lookup is sent to MCP, the model may fail to produce a valid tool call or may calculate without the required source fact. These failures can be detected from each specialist's output contract: RAG facts should contain a document citation, while an MCP step should contain a successful named tool result. A production recovery path could validate that contract, send the step back to the supervisor with the failure reason, and try the other specialist once. The retry must be bounded to prevent an infinite routing loop. The current implementation also uses keyword fallback routing when the supervisor returns an unknown label and records specialist errors as step results so the synthesizer can report partial failure honestly.
2. Compare this supervisor pattern with a single ReAct agent that has access to all tools. When is the supervisor pattern worth the added complexity?
   - A single ReAct agent is simpler and flexible for open-ended questions, but it decides both what to do and which tool to use inside one loop, making its behavior harder to predict and audit. The supervisor pattern makes the plan, route, specialist result, and termination decision explicit. That extra structure is worthwhile for mixed document-and-calculation requests, especially when calculations must use previously retrieved values and citations must be preserved. It also makes offline testing easier because each dependency can be replaced with a fake. For a one-step task with only one or two safe tools, a ReAct agent would likely be sufficient and the supervisor would add unnecessary model calls.

### Task 1.4 — RAG Agent
1. The RAG agent retrieves for a single decomposed step, not the full user query. How does this affect retrieval quality compared to retrieving for the original question?
   - A focused step often improves retrieval precision because it removes calculation instructions that are not present in the document. For example, searching for `Find FY2023 net revenue in the report` is a cleaner embedding query than searching for the full question containing both revenue retrieval and a 10% hypothetical increase. The tradeoff is that decomposition can remove useful context such as the company, fiscal year, reporting unit, or exact definition of a metric. A badly written atomic step can therefore retrieve worse results than the complete question. The planner prompt reduces this risk by making retrieval steps specific and keeping calculation dependencies in later steps.
2. If the planner produces a vague step like "find relevant financial data," how would you improve the retrieval query before sending it to the vector store?
   - I would add a query-rewriting stage that combines the vague step with the original user question, neighboring plan steps, and prior results. The rewriter should explicitly include the company, fiscal year, requested metric, units, and useful synonyms—for example, turning the vague step into `Find Meridian Motor Corporation FY2023 net revenue or sales, reported in billion yen`. I would then retrieve a slightly broader candidate set and rerank it against the specific metric. If the top results still lacked the requested terms or citation metadata, I would treat the result as low confidence and retry once with an alternate wording rather than allowing the RAG agent to invent an answer.

### Task 2.1 — Model Definition
1. Why does `models-from-code` require a self-contained file? What breaks if you reference external state (e.g., a database running only on your laptop)?
   - The model definition is executed again in an isolated Databricks serving container, not in the local process that logged it. It must contain or import all graph-building code from packaged `code_paths`, declare its dependencies, and obtain deployment-specific configuration from environment variables. An in-memory object, unpackaged local file, laptop-only database, or local network address will not exist or be reachable in that container. Model loading then fails, or inference fails when it first touches the missing state. This implementation only references intentionally managed Databricks services through portable configuration.
2. Your model calls a managed Vector Search index at inference time rather than embedding documents into the container image. What are the tradeoffs (freshness, cold-start size, latency, failure modes) of querying an external index vs. baking the corpus into the model artifact?
   - The managed index keeps the artifact small, reduces image construction and cold-start work, and lets Delta Sync refresh the searchable corpus without registering another model version. It also gives local and deployed execution one retrieval path. The costs are an extra network call, dependence on endpoint availability and permissions, possible throttling, and the possibility that an index is not ready or temporarily out of sync. Baking a tiny static corpus into the artifact removes that network dependency and can reduce lookup latency, but increases artifact and memory size, makes cold starts heavier, and requires rebuilding and redeploying whenever documents or embeddings change.

### Task 2.3 — Serving Endpoint
1. Why must you pass `DATABRICKS_TOKEN` as an environment variable to the endpoint, even though it's already authenticated to serve models?
   - Authentication to invoke the serving endpoint only authorizes the caller to reach the model. The model process becomes a separate caller when it sends outbound requests to the chat-model endpoint and Vector Search service, so those SDK clients need credentials with permission to query those resources. Here the token is injected from a Databricks secret reference rather than embedded in source or the MLflow artifact. For production I would use a least-privilege service principal instead of a personal development token.
2. What happens to in-flight requests when you deploy a new model version to the same endpoint? How does Databricks handle the transition?
   - Updating the endpoint creates a pending serving configuration and starts replicas for the new version while the existing ready configuration continues handling traffic. After the new configuration becomes ready, Databricks switches the endpoint to it; requests already accepted by old replicas can finish instead of being redirected midway through graph execution. If the new version cannot become ready, the update reports a failure and a previously healthy configuration can continue serving. Clients should still use timeouts and bounded retries for transient errors because replica startup and cutover can temporarily affect latency or availability.

### Task 3.2 — Client
1. Why is exponential backoff better than fixed-interval retries for a model serving endpoint?
   - A 429 indicates capacity pressure and a 503 commonly occurs while serving replicas are starting or scaling. Fixed-interval retries make many clients return at the same moment, repeatedly hitting the service before it has recovered. Exponential backoff gives the endpoint progressively more recovery time and reduces this synchronized retry load. Respecting `Retry-After` is even better when the service supplies it. In production I would also add random jitter so clients that failed together do not remain synchronized.
2. Your client has a `max_retries` parameter. What is the danger of setting it too high in a production system with many concurrent users?
   - Excessive retries turn a temporary capacity problem into a retry storm: every original request creates many more requests, consumes connections and worker capacity, increases cost, and makes recovery slower. Users may wait a long time for answers that are no longer useful, while newer requests queue behind stale work. Retries must therefore be bounded by both an attempt count and an overall time budget, and non-transient 4xx failures must not be retried.
3. When would you choose `ask_streaming()` over `ask()`? Give a concrete UX example.
   - I would use `ask_streaming()` for an interactive interface where the answer may be long and early text is useful—for example, a web chat that writes a multi-paragraph annual-report summary into the answer panel as chunks arrive. This improves perceived responsiveness and lets the user begin reading before generation ends. I would use `ask()` for a background job or an application that must validate, store, or transform one complete answer atomically. This particular v1 models-from-code endpoint currently returns one full chunk, but the same client is ready to display incremental SSE deltas if the endpoint later implements streaming.

### Bonus A — CI/CD (if attempted)
1. Why should the deploy step only run on `main` and not on feature branches?
   - `main` is the reviewed source of truth and represents an explicit decision that a change is ready for production. Feature branches may contain incomplete experiments, broken intermediate commits, or mutually incompatible changes. Deploying each branch would let developers overwrite the shared endpoint with unreviewed code and make it unclear which commit is serving. Pull requests should still run lint and offline tests, but only a successful merge or an intentional manual run on `main` should receive deployment credentials and update the live model.
2. What would you add to this pipeline to prevent deploying a model that performs worse than the current version? Describe the gate.
   - I would insert an `evaluate` job after tests and before deployment. It would run the candidate graph against a versioned held-out set containing retrieval-only, calculation-only, combined, citation, missing-evidence, and routing cases. The job would log accuracy, citation correctness, groundedness, calculation accuracy, failure rate, and latency to MLflow, then compare them with the currently served version. The gate would fail if a safety or citation threshold were missed, aggregate quality fell beyond an allowed tolerance, or latency exceeded its budget. The deploy job would declare `needs: [lint-and-test, evaluate]`, so the endpoint could not update unless the candidate passed both absolute thresholds and the production comparison.

### Bonus B — `databricks-agents` SDK (if attempted)
1. Compare the `agents.deploy()` approach with the manual MLflow + CLI approach from Part 2. What control do you gain or lose with each?
   - Both approaches use the same logged graph and Unity Catalog model, but `agents.deploy()` replaces manual endpoint creation, update logic, traffic configuration, authentication wiring, monitoring integration, and Review App provisioning with one higher-level call. It reduces deployment code and avoids managing a secret scope for the agent's Databricks resources. The tradeoff is less direct control over served-entity naming, traffic splits, secret references, transition behavior, and low-level endpoint configuration. The manual SDK path is preferable when those settings or a custom rollout strategy matter; Agent Framework is preferable when the standard endpoint, automatic resource authentication, tracing, and feedback workflow fit the application.
2. The Review App enables human feedback collection. How would you use this feedback to improve the agent over time? Describe a concrete feedback loop.
   - I would collect ratings and corrected answers together with each request's MLflow trace, then label failures by component: planner decomposition, supervisor route, retrieved chunks, MCP arguments, citation quality, or synthesis. Repeated examples would enter a versioned evaluation dataset. For example, if reviewers down-rate revenue-growth answers because the planner retrieves net income, I would add those traces and expected metric/page pairs, improve the planning and retrieval prompts, and evaluate the candidate against prior failures plus held-out cases. A new version would deploy only if citation, calculation, and preference scores improve without unacceptable latency regression. I would keep sampling production traces and reviewer assessments to find new failure clusters and repeat the cycle.

### Bonus C — Standalone MCP server (if attempted)
1. You moved the MCP server out of the model container. What did you gain (scaling, deployment, security, observability) and what new failure modes did you introduce (network, auth, latency, availability)?
   - Separating the MCP server lets the tool service and agent deploy, scale, roll back, and receive resource limits independently. Several agents can share one audited tool service, tool releases no longer require rebuilding the model, Databricks App permissions narrow who can invoke it, and app logs/metrics isolate tool latency and failures from model behavior. The tradeoff is a new network hop and distributed-system failure modes: DNS/TLS or routing failures, expired or insufficient credentials, connection timeouts, rate limits, cold starts, version skew between client and tools, partial outages, and added latency. The agent therefore needs explicit timeouts, bounded retries, health monitoring, and a compatible deployment/rollback policy for both services.
2. The remote MCP server now needs its own authentication. How would you secure it so that only your serving endpoint — not the public internet — can call the tools?
   - I would keep the Databricks App private, grant `CAN USE` only to the serving endpoint's service principal, and use short-lived OAuth machine-to-machine credentials or Agent Framework workload identity instead of a PAT embedded in code. The model declares the Databricks App as a resource so automatic authentication can mint scoped credentials, while the HTTPS request carries the bearer token and the Apps proxy enforces identity and permissions. I would remove broad workspace grants, rotate any fallback secret, restrict network egress/ingress where available, validate allowed tool inputs, redact authorization headers from logs, and audit calls through Databricks App logs or Unity AI Gateway.
3. When is bundling the tools in the container (Part 1) the *better* choice, and when is a separately deployed tool service (Bonus C) worth the extra moving parts?
   - Bundling is better for a small deterministic tool set used by one agent when the lowest latency, atomic model-and-tool versioning, offline execution, and operational simplicity matter more than independent scaling. It also avoids a network/auth dependency. A separate service is worth it when tools are shared by several agents, change on a different release cadence, need independent scaling or security ownership, call privileged systems, or require centralized monitoring and governance. In that case the extra deployment, availability, compatibility, and authentication work buys reuse and a clearer production boundary.
