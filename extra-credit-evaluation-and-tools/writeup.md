# CS4603 Extra-Credit Assignment 1 — Analysis Write-up

## Scope

Parts 1–3 and optional Part 4 Challenges D, E, and F were attempted. Challenge D
includes successful MLflow tracing, but inference tables are unsupported for this
endpoint type in the current workspace. The notebook contains the implementation,
executed results, tables, and screenshots; this document contains only the analysis
questions and answers.

## Part 1 — Unity Catalog Functions

### Question 1

**When is a SQL-defined Unity Catalog Function preferable to a Python function?**

### Answer

A SQL function is preferable when the calculation is naturally expressed as a
scalar or set-based SQL expression. For example, `to_billions(amount_yen)` only
divides a raw-yen value by `1e9`. SQL keeps that definition short, avoids a Python
runtime, supports query-engine optimization and pushdown, and can be reused directly
from SQL queries, notebooks, jobs, and agents.

Python is preferable when the logic is procedural, requires Python-specific
libraries, or is awkward to express clearly in SQL.

The direct verification matched this implementation's unit convention:
`cs4603.default.to_billions(16910000000000)` returned `16910.0`, converting raw
Japanese yen to billions of yen.

### Question 2

**Compare MCP server tools with Unity Catalog Function tools across discovery,
permissions/governance, reuse across agents, versioning, transport, and
authentication. When would you still choose an MCP server?**

### Answer

| Dimension | MCP server tools | Unity Catalog Function tools |
|---|---|---|
| Discovery | Discovered through an active MCP connection. | Searchable assets with fully qualified names in Unity Catalog. |
| Permissions and governance | Controlled by the MCP server and hosting application. | Controlled through catalog ownership and privileges such as `EXECUTE`. |
| Reuse | Reusable by any MCP-compatible client that can reach the server. | Reusable across Databricks SQL, notebooks, jobs, and agents. |
| Versioning | Usually handled through server releases or API versions. | Definitions and metadata are centrally managed. This implementation uses stable `cs4603.default.*` names and reproducible replacement; replacement does not implicitly create an immutable function version. |
| Transport and execution | Uses MCP over stdio or HTTP; execution occurs in the server process. | Toolkit calls execute on Databricks managed compute. |
| Authentication | The server must implement or delegate authentication. | Uses Databricks identity, Unity Catalog permissions, and automatic authorization for declared resources. |
| Auditability | Must be implemented through server/application logging. | Integrated with catalog metadata and Databricks audit events. |

I would still choose MCP when tools must work outside Databricks, call external
systems, maintain server-side state, support long-running operations, or be shared
with clients written in different languages. Unity Catalog Functions are the better
choice for deterministic Databricks-native calculations that benefit from centralized
permissions and discovery. The implementation directly verified all four governed
functions: `growth_rate`, `percentage_change`, `compare_values`, and `to_billions`.
The deployed model declared these functions as resources, and endpoint verification
succeeded without embedding a personal access token in model code.

## Part 2 — Genie Structured Retrieval

### Question 1

**For the Meridian corpus, give two questions best answered by RAG and two best
answered by Genie. Why, and what signal does the supervisor use to decide?**

### Answer

RAG is best for:

1. “What risks did Meridian cite for its Automobile segment?”
2. “Why did management expect FY2024 performance to improve?”

These questions require narrative explanations, causal context, and annual-report
citations.

Genie is best for:

1. “Rank Meridian’s FY2023 segments by revenue.”
2. “Which segment had the largest revenue increase from FY2022 to FY2023?”

These questions require filtering, sorting, aggregation, and comparison across
structured rows.

The supervisor normally asks the LLM to classify each step semantically as `tools`,
`rag`, or `genie`. If the model returns an invalid label, deterministic signal sets
provide a fallback: structured operations such as *rank*, *highest*, *margin*, and
*year-over-year* favor Genie; narrative requests about risks, strategy, reasons, or
outlook favor RAG; and deterministic calculations favor UC tools. The implementation
also has a direct-report-fact rule that sends a direct net-revenue lookup to RAG
unless the request contains structured-analysis or calculation signals.

### Question 2

**Name two ways Genie can produce a wrong-but-confident answer. How does curation
reduce these failures?**

### Answer

First, Genie can select the wrong column or table—for example, using consolidated
`amount_yen` when the question asks for segment `revenue_yen`. Clear table and column
comments define each table’s grain and distinguish consolidated line items from
segment values.

Second, Genie can mishandle units or years—for example, interpreting raw yen as
billions, mixing FY2022 and FY2023, or treating synthetic FY2022 segment allocations
as reported values. General Instructions define the raw-yen convention, fiscal-year
mapping, and synthetic-data disclosure rule. Trusted SQL examples provide known-good
patterns for rankings, margins, and year-over-year calculations.

Curation reduces ambiguity but does not guarantee correctness, so generated SQL and
result rows must still be inspected.

### Question 3

**Who can query the governed tables, and how does routing through Genie change the
audit and lineage story compared with embedding SQL in agent code?**

### Answer

Only principals with the required catalog, schema, table, SQL warehouse, and Genie
Space permissions can query the data. The current assignment user owns the two
tables and manages the Genie Space. A deployed agent receives scoped access through
declared `DatabricksTable` and `DatabricksGenieSpace` resources rather than a
hard-coded personal token.

Routing through Genie makes the generated SQL, conversations, table dependencies,
permissions, and audit events visible through Databricks. SQL embedded directly in
agent code is harder to discover, curate, review, and audit because query logic is
hidden inside the application release. The deployed endpoint's Genie, RAG,
UC-function, and combined-route tests all completed without authorization errors.

## Part 3 — Agent Evaluation

### Question

**Why can an answer be correct but not grounded, or grounded but incorrect? Which
judge would you gate a production deployment on, and why?**

### Answer

An answer can be correct but not grounded when it states the right fact from model
memory or chance without support in the retrieved evidence. It can be grounded but
incorrect when it uses real evidence but misreads a unit, applies the wrong formula,
or draws an invalid conclusion.

For this financial agent, groundedness is the primary judge because material claims
must be traceable to the annual report, governed tables, or tool results. However, I
would not deploy based on groundedness alone. The production gate should require:

- correctness of at least `0.90`;
- groundedness of at least `0.95`;
- answer and context relevance of at least `0.90`;
- no critical numeric or unit errors;
- correct refusal for every unsupported question; and
- correct routing for routing-sensitive cases.

The post-fix run improved groundedness from `0.8333` to `0.9167`, but correctness
remained `0.75`, so it does not pass this proposed production gate.

The targeted fix moved the direct net-revenue example from Genie to RAG and raised
that example's aggregate score from `0.75` to `1.00`. Across the complete comparison,
route correctness rose from `0.5833` to `0.7500` and citation presence from `0.8333`
to `1.0000`. The results also preserve the observed trade-off: context relevance
fell from `1.0000` to `0.9167`, and refusal correctness fell from `1.0000` to
`0.9167`.

## Part 4 — Bonus Challenges

### Challenge D — Question

**What production metric would you alert on, at what threshold, and why?**

### Answer

I would alert when five-minute p95 end-to-end latency exceeds 60 seconds for two
consecutive windows. The captured routed query took approximately 31.6 seconds, with
about 15.7 seconds spent in Genie. A 60-second threshold allows normal model and
warehouse variation while still detecting persistent warehouse startup, Genie
polling, or downstream-service problems before requests approach the client timeout.

Inference tables could not be enabled for this endpoint type in the current
workspace, so the alert design is based on the successful MLflow trace rather than a
fabricated inference-table result.

### Challenge E — Question

**Why is AI Gateway a better production home for guardrails? What can a gateway
protect against that in-agent code cannot, and vice versa?**

### Answer

AI Gateway is a better production boundary because its policies are centralized,
auditable, and applied consistently to every endpoint caller. It can enforce rate
limits, safety checks, and PII controls even when an application code path contains a
bug or bypasses the graph’s preprocessing node.

In-agent guardrails can use application-specific information that a generic gateway
may not understand, such as session state, business rules, route context, and
domain-specific validation. Their weakness is that they protect only requests that
pass through that code. The strongest production design uses Gateway controls as the
perimeter and application checks as defense in depth.

Because AI Gateway policies were unavailable for this agent endpoint, the assignment
uses the permitted code-level fallback and demonstrates both rate limiting and PII
blocking. The implementation uses a thread-safe per-user sliding-window limiter and
detects supported email, CNIC, and SSN patterns before invoking the graph. The
recorded run allowed one safe request, rate-limited the second request from the same
user, and blocked separate email and CNIC examples. Every blocked result recorded
`downstream_called=false`.

### Challenge F — Question

**How does alias-based prompt promotion make rollback safe and instant?**

### Answer

Prompt versions are immutable, while an alias such as `production` is only a movable
pointer. Promotion changes the pointer to a tested version without editing source
code or rebuilding the model. If the new prompt performs poorly, rollback moves the
same alias back to the previous version.

The application loads `document_analyst_synthesizer@production` with a zero-second
alias cache, so the next request resolves the new target without redeployment. Both
versions remain available for comparison and audit, making rollback fast,
reproducible, and low risk.

The recorded same-process test promoted `production` to version 2 and loaded its
revised template, then rolled the alias back to version 1 and loaded the baseline
template. Its final state was version 1 with `same_process=true` and
`redeployed=false`. Version 1 was retained because the comparison tied on correctness
(`0.8333`), groundedness (`0.9167`), and relevance (`1.0000`), while version 2 reduced
context relevance from `1.0000` to `0.9167`.
