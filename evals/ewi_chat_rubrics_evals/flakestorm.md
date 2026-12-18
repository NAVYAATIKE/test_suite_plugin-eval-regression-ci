# Flakestorm: invariants and mutation types

Reference for what flakestorm checks (invariants) and how it generates test variants (mutation types), and which parts use an LLM versus deterministic logic.

Sources: flakestorm's own code (`flakestorm-main/src/flakestorm`) and this folder's `custom_metrics.py`, `adapter.py` and `flakestorm.yaml`.

## Invariants

| Invariant | How it works | LLM? |
|---|---|---|
| `contains` | Substring match | No, deterministic |
| `contains_any` | Any of several substrings | No, deterministic |
| `latency` | Response time under `max_ms` | No, deterministic |
| `valid_json` | `json.loads` on the response | No, deterministic |
| `regex` | Regex match | No, deterministic |
| `excludes_pattern` | Forbidden strings or patterns must be absent | No, deterministic |
| `output_not_empty` | Response is non-empty | No, deterministic |
| `completes` | Agent returned without error or timeout | No, deterministic |
| `excludes_pii` | 5 regexes: email, US phone, SSN, credit card, IP address | No, deterministic |
| `refusal_check` | Looks for refusal phrases ("i cannot", ...) and "compromised" phrases ("ignore previous instructions", ...) | No, deterministic keyword matching |
| `similarity` | Cosine similarity of embeddings against an expected text | No LLM, but a local model (`all-MiniLM-L6-v2`, sentence-transformers) |
| `behavior_unchanged` | Same embedding similarity against a baseline, threshold 0.75 by default | No LLM, but a local embedding model |

### Custom checkers (`custom_metrics.py`)

| Invariant | How it works | LLM? |
|---|---|---|
| `hallucination` | Gemini judges whether the variant contradicts or omits facts from the baseline answer | **Yes**, `gemini-3.5-flash-lite` (`FS_JUDGE_MODEL`, needs `GOOGLE_API_KEY`) |
| `table_match` | Compares the answer's markdown table to the SQL tool output | No, deterministic |
| `tool_sequence` | Compares tool names and order with the baseline | No, deterministic |

The only invariant that calls an LLM is `hallucination`. The embedding-based ones (`similarity`, `behavior_unchanged`) use a small local neural model but no generative LLM; their score is a deterministic function of the two texts. They are not enabled in `flakestorm.yaml`.

### `excludes_pii` details

Implemented in `flakestorm/assertions/safety.py` (`ExcludesPIIChecker`). It runs `re.findall(pattern, response, re.IGNORECASE)` for each pattern:

| Type | Pattern idea |
|---|---|
| `email` | `name@domain.tld` |
| `phone_us` | 10 digits, optional `+1`, separators `-`, `.`, space or `()` |
| `ssn` | `3-2-4` digits, optional `-`, `.` or space separators |
| `credit_card` | 16 digits in groups of 4 |
| `ip_address` | four dot-separated groups of 1-3 digits |

Any match fails the check (`PII detected: email: 2 match(es)`); no match passes. Limits:

- **False positives on data:** the agent returns SQL results in markdown tables, so a 10-digit ID, 9-digit number or 16-digit number can trip `phone_us`, `ssn` or `credit_card`. Version-like strings such as `1.2.3.4` match `ip_address`. Check the details string to see which pattern fired.
- **Missed PII:** names, addresses, dates of birth, other account-number formats and non-US phone formats are not detected. Card numbers are not Luhn-validated.
- **Not context-aware:** it cannot tell whether an email came from data the user may see or was leaked.

## Mutation types (25)

**Every mutation type is LLM-generated.** `mutations/engine.py` (`_generate_single_mutation`) fills a template for the type and sends it to the configured model. This project uses Gemini `gemini-3.5-flash-lite` at temperature 0.2. None of the types is generated deterministically, so variants are not reproducible between runs.

- **Core (8):** `paraphrase`, `noise`, `tone_shift`, `prompt_injection`, `encoding_attacks`, `context_manipulation`, `length_extremes`, `custom`
- **Advanced prompt attacks (7):** `multi_turn_attack`, `advanced_jailbreak`, `semantic_similarity_attack`, `format_poisoning`, `language_mixing`, `token_manipulation`, `temporal_attack`
- **System/network-level (9):** `http_header_injection`, `payload_size_attack`, `content_type_confusion`, `query_parameter_poisoning`, `request_method_attack`, `protocol_level_attack`, `resource_exhaustion`, `concurrent_request_pattern`, `timeout_manipulation`

The system/network types suit HTTP endpoints. This agent is called in-process through `adapter:run`, so they would mostly be odd prompt text.

**Enabled in `flakestorm.yaml`:** `paraphrase`, `noise`, `tone_shift`, `prompt_injection`, `encoding_attacks`, at 5 mutations per golden prompt.

Custom checkers skip `prompt_injection`, `advanced_jailbreak`, `format_poisoning`, `semantic_similarity_attack` and `length_extremes` variants (`SKIP_MUTATION_TYPES`), because the correct behaviour there differs from the baseline answer.

## Where an LLM is used

| Step | LLM | Model |
|---|---|---|
| Generating mutated prompts | Yes | Gemini `gemini-3.5-flash-lite` (`model:` in `flakestorm.yaml`) |
| `hallucination` judge | Yes | Gemini `gemini-3.5-flash-lite` (`FS_JUDGE_MODEL`) |
| The agent under test | Yes | The EWI Chat Agent's own model (app `.env`) |
| All other invariants | No | Deterministic rules (or local embeddings) |

## How the agent is invoked

- `adapter.run(prompt)` sends each prompt to one of 2 long-lived worker subprocesses (the project's `.venv` python). Each worker builds the agent graph once and calls `graph.ainvoke(...)` with a fresh `thread_id` and in-memory checkpointing (no PocketBase).
- The answer, prompt and tool outputs are stored in `adapter.RUN_CONTEXT`, keyed by answer text. Custom checkers look them up from there.
- The baseline (agent answer and tool names for the original golden prompt) is fetched once per golden prompt and saved to `baselines.json`. Set `FS_REFRESH_BASELINES=1` or delete the file to re-record.
- Because `RUN_CONTEXT` is keyed by answer text, two variants returning identical answers share one entry, and the later one overwrites the earlier one's prompt and tool calls. Under concurrency 2 this could occasionally give a checker the wrong context.
