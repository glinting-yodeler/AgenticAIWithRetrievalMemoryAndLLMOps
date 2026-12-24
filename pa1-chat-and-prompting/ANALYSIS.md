# PA-1 Analysis Answers

## Part 1: Chat Client V1

### Task 1.3: Message History Management

**1. If early context keeps getting dropped, how can the engine preserve the main idea of the removed messages without sending them again in full?**

Use a rolling summary of truncated messages. Before old turns are removed, compress their stable facts, user preferences, decisions, and unresolved tasks into a short memory message. Another option is retrieval-based memory, where old turns are stored outside the context window and only relevant snippets are fetched when needed.

**2. Why must the system prompt be protected from truncation?**

The system prompt defines the model's role, constraints, formatting rules, and tool behavior. If it is removed, later responses may ignore the required behavior. In `chat/client.py`, `_truncate_history()` removes only messages after index `0`, so the system prompt is preserved.

### Task 1.4: Token Budgeting

**1. Is `prompt_tokens + completion_tokens` a correct measure of how full the next request will be? What does it measure, and what does it miss?**

No. `prompt_tokens + completion_tokens` measures tokens consumed by a completed API call, which is useful for cost and usage tracking. It does not directly measure the next request size because the next request depends on retained history, the next user message, tool schemas, tool results, and reserved completion space.

**2. Give one case where the 80% warning comes too late to avoid a failed call. How would you change the budgeting logic to catch that earlier?**

If the user pastes a very large document in one message, the conversation can jump from below 80% to over the context limit before the warning helps. The safer check is to estimate the full next request before calling the model:

```text
system prompt + retained history + new user message + tool schemas + reserved output budget
```

If that estimate is too large, truncate, summarize, or reject the oversized input before sending the API request.

## Part 2: Understanding Your LLM

### Task 2.1: Tokenisation Deep Dive

| Content Type | Encoding | Characters | Tokens | Characters per Token |
|---|---:|---:|---:|---:|
| Prose English | cl100k_base | 1302 | 204 | 6.382 |
| Prose English | o200k_base | 1302 | 204 | 6.382 |
| Python code | cl100k_base | 713 | 163 | 4.374 |
| Python code | o200k_base | 713 | 165 | 4.321 |
| JSON | cl100k_base | 361 | 91 | 3.967 |
| JSON | o200k_base | 361 | 92 | 3.924 |
| Markdown | cl100k_base | 314 | 63 | 4.984 |
| Markdown | o200k_base | 314 | 63 | 4.984 |
| Mathematical notation | cl100k_base | 495 | 166 | 2.982 |
| Mathematical notation | o200k_base | 495 | 165 | 3.000 |

**1. Which content type had the highest characters-per-token ratio? The lowest? What practical implication does this have?**

Prose English had the highest ratio at `6.382` characters per token for both tokenizers. Mathematical notation had the lowest ratio, with `2.982` for `cl100k_base` and `3.000` for `o200k_base`. This means prose is token-efficient, while symbolic text, equations, code, and structured data consume context faster.

**2. Did `cl100k_base` and `o200k_base` produce meaningful differences? Which tokenizer was more efficient for which content types, and why?**

The differences were small. Both tokenizers were identical for prose and Markdown. `cl100k_base` was slightly more efficient for Python code and JSON, while `o200k_base` was slightly more efficient for mathematical notation. Content type mattered more than tokenizer choice because symbols, punctuation, and short identifiers tokenize less compactly than common prose.

**3. Estimate the maximum number of words of plain English prose that fit in a 4,096-token context window. Show your calculation.**

The prose sample had about `200` words and `204` tokens.

```text
words per token = 200 / 204 = 0.980
4096 * 0.980 = 4016 words
```

So a 4,096-token window fits roughly `4,000` words of similar prose before reserving space for the system prompt, instructions, and output.

### Task 2.2: Context Window - Lost in the Middle

The haystack had `54,542` tokens before insertion and `54,596` tokens after inserting the target record.

| Needle Position | Correct Trials | Total Trials | Recall |
|---|---:|---:|---:|
| Beginning | 3 | 3 | 1.000 |
| Middle | 3 | 3 | 1.000 |
| End | 3 | 3 | 1.000 |

**1. Report your recall results by position. Is there a positional effect? Is it consistent across trials?**

Recall was `3/3` at the beginning, `3/3` in the middle, and `3/3` at the end. There was no observed positional effect in this run, and all three trials at each position returned the correct sector `d4e8a2`.

**2. Why might a model have structurally lower recall for facts placed in the middle of the context? What does this suggest about attention?**

Long-context models often attend more strongly to the beginning and end of the prompt. The beginning contains task framing, and the end is closest to generation. Middle facts can become less salient, especially inside repetitive records. This run did not show that failure, but the risk is why long-context systems often use retrieval and evidence placement instead of sending one huge prompt.

**3. Describe a real system where middle-of-context recall failure would cause a silent bug. What would the failure look like? Give one design guideline.**

A legal QA system could miss an exception clause buried in the middle of a long contract and answer using only the easier-to-attend beginning or end. The bug would be silent because the answer could sound confident while omitting the controlling clause. A design guideline is to retrieve relevant chunks, place critical evidence near the question, and require citations to the exact source passage.

### Task 2.3: Model Comparison

| Model | TTFT Seconds | Total Latency Seconds | Output Tokens | Quality Score | Cost Proxy |
|---|---:|---:|---:|---:|---:|
| databricks-meta-llama-3-3-70b-instruct | 3.830 | 6.605 | 198 | 4 | 0.004243 |
| databricks-gemma-3-12b | 3.590 | 6.974 | 348 | 3 | 0.002486 |
| databricks-meta-llama-3-1-8b-instruct | 3.986 | 5.064 | 304 | 3 | 0.001954 |

**1. If TTFT is 3x worse for the larger model but quality is only marginally better, where would you still pick the larger model? Where would you always pick the smaller model?**

I would still pick the larger model for high-stakes tasks where correctness matters more than latency, such as legal analysis, financial policy interpretation, or complex customer-support escalation. I would pick the smaller model for low-risk, high-volume, latency-sensitive tasks such as routing, autocomplete, short FAQ answers, or simple rewrites.

**2. What does TTFT measure that total latency does not? Name a product feature where TTFT is more important.**

TTFT measures how long the user waits before the first streamed token appears. Total latency measures when the whole response finishes. TTFT is especially important for streaming chat interfaces because seeing the first token quickly makes the product feel responsive.

**3. Your cost proxy is an estimate. Name two real-world pricing factors it ignores.**

It ignores real provider input/output token pricing and serving overhead such as endpoint warmup, retries, concurrency, provisioned throughput, and cached-token discounts.

## Part 3: Prompt Engineering Science

### Task 3.1: PTCF Ablation Study

| Variant | Precision | Recall | F1 Score | Token Count | Latency Seconds |
|---|---:|---:|---:|---:|---:|
| ptcf_baseline | 1.000 | 1.000 | 1.000 | 43997 | 23.484 |
| ptcf_task_only | 1.000 | 1.000 | 1.000 | 44036 | 18.361 |
| ptcf_context_only | 1.000 | 1.000 | 1.000 | 44054 | 18.539 |
| ptcf_persona_only | 1.000 | 0.900 | 0.947 | 44030 | 16.180 |
| ptcf_task_format | 1.000 | 0.875 | 0.933 | 44072 | 19.627 |
| ptcf_full | 1.000 | 0.825 | 0.904 | 44162 | 17.218 |
| ptcf_format_only | 1.000 | 0.800 | 0.889 | 44033 | 14.845 |

Exact-match normalization trims and lowercases keys/values, then compares exact `Record-ID -> Sector` pairs. The parser also handles direct JSON, nested JSON/list outputs, `FINAL_JSON`, and plain text mappings before scoring.

**1. Which single PTCF component had the largest marginal F1 gain when added to the simplest baseline? Report the exact scores before and after the change.**

No single component improved over the simplest baseline in this run because `ptcf_baseline` already scored `1.000` F1. `ptcf_task_only` and `ptcf_context_only` tied the baseline at `1.000`, so their marginal gain was `0.000`. Persona, Format, Task+Format, and Full PTCF lowered recall relative to the baseline.

**2. Did the full PTCF prompt always beat two-component prompts? Identify any cases where adding a component hurt performance and give a concrete explanation.**

No. Full PTCF scored `0.904`, while the two-component `ptcf_task_format` scored `0.933`, and the one-component Task and Context prompts both scored `1.000`. Adding more constraints hurt recall in this run. A concrete explanation is that the long structured prompt may have made the model more conservative or distracted it from returning every requested ID, so precision stayed `1.000` but recall dropped.

**3. Did the model ever produce entity types outside the schema, such as person names or locations? Which prompt component reduced that behavior the most?**

Precision was `1.000` for every variant, so the model did not produce extra incorrect mappings outside the expected `Record-ID -> Sector` schema in the scored outputs. The main error pattern was missing target records, not hallucinating wrong entity types. The Format component is the component most directly designed to reduce schema violations, although in this run it lowered recall.

**4. Your evaluator uses exact string matching. How would the scores change under fuzzy matching, and is exact-match a fair metric for this task? State the tradeoff clearly.**

Fuzzy matching would probably not change much because the fields are short IDs and sector codes, not prose spans. Exact-match is fair for this task because downstream systems need the exact sector for each exact record ID. The tradeoff is that exact matching is strict, but that strictness is appropriate for structured extraction.

### Task 3.2: Prompting Strategies Comparison

Best PTCF base selected for strategies: `ptcf_task_only`.

| Strategy | Precision | Recall | F1 Score | Token Count | Latency Seconds |
|---|---:|---:|---:|---:|---:|
| strategy_zero_shot | 1.000 | 1.000 | 1.000 | 44036 | 19.195 |
| strategy_few_shot | 1.000 | 1.000 | 1.000 | 44185 | 21.157 |
| strategy_cot | 1.000 | 0.900 | 0.947 | 44100 | 32.791 |

**1. Rank the three strategies by F1 score. Does the ranking match your expectation? State any surprises.**

Zero-shot and few-shot tied for first at `1.000` F1. CoT ranked last at `0.947` F1. The surprise is that few-shot did not improve over zero-shot; the best PTCF base prompt was already strong enough for perfect extraction.

**2. Did CoT help, hurt, or make no measurable difference on this extraction task? Explain what that implies about when CoT is useful.**

CoT hurt performance. It reduced recall from `1.000` to `0.900` and had the highest latency at `32.791s`. This suggests CoT is not automatically useful for exact extraction. It is better suited to multi-step reasoning tasks, while extraction benefits more from concise instructions and strict output structure.

**3. Few-shot examples consume context. At what point would adding more examples start to reduce performance because the document itself no longer fits comfortably? Explain how you would test that threshold.**

In this run, 2-shot used `44,185` tokens compared with `44,036` for zero-shot, with the same `1.000` F1. More examples would start hurting when they crowd out the document, distract from the real target IDs, or push the prompt too close to the model's context limit. I would test `0`, `1`, `2`, `5`, `10`, and `20` examples while keeping the haystack, target IDs, model, and evaluator fixed.

**4. You used 2-shot. Would 5-shot likely improve, stay flat, or degrade? Give a reasoned prediction and describe the experiment you would run to verify it.**

I predict 5-shot would stay flat or degrade. Since 2-shot already tied zero-shot at `1.000`, there is no F1 room to improve, but there is room to increase token cost and distraction. I would verify by generating five synthetic examples outside the test haystack and comparing F1, token count, and latency against zero-shot and 2-shot.

## Part 4: Chat Client V2

### Task 4.2: Tool Loop Analysis

**1. A task may need more than 5 tool calls. Give two ways to handle that, and state what each option gives up.**

One option is to increase `max_turns`, which supports longer tasks but increases latency, cost, and loop risk. Another option is to build higher-level tools that do more work per call, which reduces loop length but makes tools more complex and less flexible.

**2. When the model returns several tool calls at once, does your code run them one by one or in parallel? Explain the tradeoff.**

The code runs multiple tool calls one by one in the order returned by the model. Sequential execution is simpler, deterministic, and easier to debug. Parallel execution could reduce latency for independent tools but would require more complex ordering and error handling.

**3. If a tool raises an exception, should the loop stop, skip the tool, or pass the error back to the model? Pick one and justify it.**

The loop should pass the error back as a tool result. That is what this implementation does: invalid JSON, missing arguments, unknown tools, and tool exceptions become error strings appended with the matching `tool_call_id`. This lets the model recover or produce a final explanation instead of crashing the client.

**4. What is the difference between one API call with tool support and a loop that keeps calling the model after tool results come back? Give an example.**

One API call with tool support lets the model request a tool, but the model still needs another call to see the tool result and produce the final answer. The loop performs that process repeatedly until no more tool calls are requested. For example, a Honda report question can require document lookup, calculator use, and then a final grounded answer.

## Part 5: Failure Modes and Final Experiment

### Task 5.1: Failure Modes

| Failure Class | Stage | Observed Result | Handled |
|---|---|---|---|
| Wrong tool choice | Failure | Calculator-only setup returned `3141` instead of the document code | True |
| Wrong tool choice | Fix | Document lookup returned `OMEGA-88-TANGO` | True |
| Loop pressure | Failure | Returned `Task incomplete: maximum tool calls reached.` | True |
| Loop pressure | Fix | Returned final answer for `2 + 2`: `4` | True |
| Bad arguments | Failure | Calculator could not evaluate `"two plus two"` as a numeric expression | True |
| Bad arguments | Fix | Prompt normalized the expression and returned `4` | True |

**1. For bad arguments, where should the check happen: before the tool runs, inside the tool, or in a separate validation step?**

The check should happen inside the tool because the tool is the execution boundary and cannot trust model-generated arguments. A separate validation step before execution is also useful because it can catch missing or malformed arguments and return a clean tool error. Prompt-only validation is not enough.

**2. Can loop pressure occur during a normal user request, not just a test you designed? Which requests are most likely to trigger it?**

Yes. Loop pressure can happen in normal requests that ask for repeated verification, exhaustive search, multi-step research, or high certainty. Debugging agents and document-search agents are especially likely to trigger it because the model may keep calling tools instead of deciding it has enough evidence.

**3. After adding fixes, did any fix create a new problem? Describe one second-order effect.**

Yes. Strict validation makes calculator use safer, but it can also reject harmless extensions such as variables, named constants, or word-number expressions. Similarly, limiting tool calls prevents runaway loops but can stop legitimate complex tasks before completion.

### Task 5.2: Final Experiment

| Condition | Configuration | Quality Score | Latency Seconds | Total Tokens |
|---|---|---:|---:|---:|
| Condition 1 | Baseline | 1 | 9.901 | 534 |
| Condition 2 | Prompt Only | 5 | 4.385 | 7246 |
| Condition 3 | Prompt + Strategy | 5 | 3.337 | 7413 |
| Condition 4 | Prompt + Strategy + Tools | 5 | 4.603 | 1243 |

**1. Create a table with quality score and total token count for all four conditions. What is the token cost of each quality gain step?**

| Step | Quality Change | Token Change | Token Cost per Quality Point |
|---|---:|---:|---:|
| Baseline -> Prompt Only | `+4` | `+6712` | `1678.00` |
| Prompt Only -> Prompt + Strategy | `0` | `+167` | No quality gain |
| Prompt + Strategy -> Prompt + Strategy + Tools | `0` | `-6170` | Same quality with fewer tokens |

The main quality gain came from adding document grounding in the prompt. The tool condition preserved quality while reducing token use sharply compared with putting the report context directly in the prompt.

**2. Compare Condition 1 with Condition 4. How large is the quality gap, and is the extra engineering worth it for every use case?**

Condition 1 scored `1`, while Condition 4 scored `5`, so the quality gap was `4` points. For document-grounded financial questions, the extra engineering is worth it because the baseline used the wrong source figure. It is not worth it for every use case, such as low-risk brainstorming or generic rewriting.

**3. For this document-grounded query, which part mattered most: prompt design, tool use, or step-by-step reasoning?**

Grounding mattered most for correctness: Prompt Only raised quality from `1` to `5`. Tool use mattered most for efficiency: Prompt + Strategy + Tools kept quality at `5` while using `1,243` tokens instead of `7,413`. Step-by-step strategy did not improve quality over Prompt Only in this run.

**4. Give one case where Condition 1 is the right choice even if it scores lower.**

Condition 1 is reasonable for low-stakes generic tasks that do not require source-grounded facts, such as brainstorming names, drafting casual text, or explaining a common concept. It is not appropriate for document-specific questions where missing context causes hallucination.
