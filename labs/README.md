# Labs

## 1. What belongs here

Every file directly in this folder should be a real, standalone, runnable lab
written against [`LAB_TEMPLATE.md`](LAB_TEMPLATE.md): a learner opens it, works
through a realistic scenario with guided and independent sections, and can tell
for themselves — by running something, not by reading a narrated answer — whether
they succeeded. The 17 legacy `Part_*.md` files live under
[`labs/archive/`](archive/), moved out of the main listing on purpose: they are
**examples**, prose excerpts from the book with code embedded inline, written
before this template existed, kept as source material pending replacement. They
are not labs, they do not meet the rubric below, and they do not count as coverage
for any chapter — a chapter with only a legacy example file listed against it is
still `not started` in the status table in Section 5.

## 2. Design philosophy

This lab spec borrows deliberately from four existing courseware standards rather than inventing conventions from scratch. In each case, one core idea was adopted and the surrounding apparatus was rejected as too heavy for a volunteer, plain-Markdown repository.

**[The Carpentries Workbench](https://carpentries.github.io/workbench/)** — adopted: every lab opens with explicit, learner-facing objectives and closes with a "Key Points" recap. This is the single most effective structural device Carpentries lessons use to keep a lab honest about what it's actually teaching. Rejected: the full R/Quarto build-tooling pipeline (episode YAML, rendering pipeline, lesson-check CI). This repo is plain Markdown; standing up a Quarto toolchain for ~94 labs would be a bigger project than the labs themselves.

**[freeCodeCamp's challenge specification](https://contribute.freecodecamp.org/)** — adopted: the separation of required front matter, a description/scenario, a hint ladder, seed (starter) contents, and a maintained solution that must pass its own tests. This maps directly onto this repo's existing "gentle → moderate → strong → solution" hint-ladder convention (already used in the legacy 8.2B file), so it was kept rather than replaced. Rejected: freeCodeCamp's rigid, platform-specific automated-grader test-string format. This repo adopts the *spirit* — an executable, learner-run, pass/fail self-check — not freeCodeCamp's literal grading DSL, which assumes a hosted platform this repo doesn't have.

**JOSE (Journal of Open Source Education) review criteria, Achieve OER rubrics, and the Quality Matters higher-ed rubric** — despite very different scopes, all three converge on one demand: objectives, activities, and assessment must visibly align — a reviewer should be able to trace each stated objective to the exercise that practices it and the check that verifies it. Adopted: a required citation/traceability line (a table) mapping each learning objective to its knowledge-item citation, the section that practices it, and the self-check item that verifies it. Rejected: Quality Matters' full 8-standard, 42-specific-review institutional accreditation process, and JOSE's formal peer-review/editorial workflow. Those are built for institutional certification of courses; this repo needs the *alignment principle*, not the certification apparatus, so only the traceability requirement was kept.

## 3. Lab quality rubric

A reviewer should be able to check a lab against this list in a few minutes. Each line is a yes/no call against the lab as written — not a subjective quality judgment.

- [ ] **Cites specific knowledge items.** The lab's front matter names one or more specific chapter knowledge items it reinforces (chapter ID + phrase, per the citation convention in Section 6) — not just a chapter number.
- [ ] **The learner does the work.** The "You Do" section requires the learner to write or complete real code/config themselves; the lab is not a walkthrough the learner reads passively.
- [ ] **Stands alone.** The lab is comprehensible and completable without the learner having the surrounding book chapter open — necessary context is restated in the Scenario/Setup, not assumed.
- [ ] **Starter code runs as given.** `starter.py` (or equivalent) installs and executes without errors before the learner has changed anything — it may fail its own tests (that's the point), but it must not crash on import/setup.
- [ ] **Solution runs, dependencies pinned.** `solution.py` passes `test_lab.py` (or equivalent), and `requirements.txt` pins exact versions matching the lab's `frameworks` front-matter field.
- [ ] **Learner-verifiable success.** There is a concrete, learner-executed check (a test suite, a script, an observable behavior) that yields a pass/fail signal — not a narrated "did you get the right answer?" Q&A.
- [ ] **Realistic scenario.** The exercise is framed around a plausible practitioner situation (a named system, a real failure mode or requirement), not an arbitrary toy ("add two numbers").

## 4. Maturity ladder

Adapted, lighter-weight, from the [Carpentries lesson life cycle](https://cdh.carpentries.org/lesson-life-cycle.html):

| Stage | Meaning |
|---|---|
| `example` | Prose-with-embedded-code, not written against the template — this is where the 17 legacy files sit today, under `labs/archive/`, pending replacement. Not counted as chapter coverage. |
| `draft` | Written against `LAB_TEMPLATE.md` and passes the Section 3 rubric on inspection, but has not yet been worked through by anyone other than its author. |
| `piloted` | At least one person other than the author has worked through the lab end-to-end and logged any issues found. |
| `stable` | Piloted, revised in response to that feedback, and the solution has been re-verified to still run (dependencies current, tests passing). |

`labs/8.2B_circuit_breaker/lab.md` enters at a **maintainer-verified `draft`** stage: the maintainer has run the solution and confirmed its tests pass, but no external learner has piloted it yet, so it has not yet earned `piloted`.

## 5. Chapter status table

One row per canonical chapter (94 total, from `cert_mapping/README.md`, Part 4 extended to include chapter 4.1). "Existing example file(s)" lists legacy files worth checking for salvageable content — being listed does **not** imply any maturity beyond `example`; per Section 1, legacy files never count as coverage on their own.

**Path note:** filenames below are bare (e.g. `Part_01_Chapter_1.1_Labs.md`) — every legacy example file actually lives under [`labs/archive/`](archive/), so that filename is at `labs/archive/Part_01_Chapter_1.1_Labs.md`. They were moved there deliberately, out of the main `labs/` listing, so a contributor browsing `labs/` sees real labs and the template first, not 17 files that aren't labs.

### Part 1

| Chapter ID | Existing example file(s) | Current maturity | Notes |
|---|---|---|---|
| 1.1A | Part_01_Chapter_1.1_Labs.md | **draft** | Layered response renderer for an agent's answers, errors, and confidence, see [`labs/1.1A_layered_response_renderer/lab.md`](1.1A_layered_response_renderer/lab.md). Covers 1.1A; 1.1B is planned separately. Built from scratch (the legacy file supplied only the "expand the problematic step" idea). Uses `labs/_kit`; its live Layer 2 has not yet been run in Colab. Source mapping: Ambiguous — file covers 1.1A or 1.1B, never specifies which. |
| 1.1B | Part_01_Chapter_1.1_Labs.md | **draft** | Route agent actions to human control, shrink the review queue safely, and write WCAG checks for agent-written approval cards, see [`labs/1.1B_approval_router_audit/lab.md`](1.1B_approval_router_audit/lab.md). Live and Colab runs pending. Source mapping: Ambiguous — same file as 1.1A; never specifies which. |
| 1.2 | none | **draft** | Build a ReAct loop with schema checks and stop reasons, then compare it with Plan-and-Execute on service-desk tickets, see [`labs/1.2_react_vs_plan_execute/lab.md`](1.2_react_vs_plan_execute/lab.md). Live and Colab runs pending. |
| 1.3 | none | **draft** | Build a supervisor that checks every handoff in a five-agent help desk, contains failures, and compares it with one agent, see [`labs/1.3_handoff_contract_supervisor/lab.md`](1.3_handoff_contract_supervisor/lab.md). Live and Colab runs pending. |
| 1.4 | none | **draft** | Gate model-perceived help-desk tickets before storing them, and resolve "same problem as before" by resident, category and time, see [`labs/1.4_perception_memory_pipeline/lab.md`](1.4_perception_memory_pipeline/lab.md). Live and Colab runs pending. |
| 1.5A | none | **draft** | Build a checkpointed, schema-checked state machine that resumes permit intake after a lost acknowledgement without filing duplicates, see [`labs/1.5A_checkpointed_state_machine/lab.md`](1.5A_checkpointed_state_machine/lab.md). Live and Colab runs pending. |
| 1.5B | none | **draft** | Build a travel-desk graph that routes requests, sends unclear ones to a person, and resumes a rate-limited two-leg booking from its last checkpoint, see [`labs/1.5B_resumable_travel_graph/lab.md`](1.5B_resumable_travel_graph/lab.md). Live and Colab runs pending. |
| 1.6 | Part_01_Chapter_1.6_Labs.md | **draft** | Keep a research agent's state bounded without losing early facts, and run its independent searches concurrently, see [`labs/1.6_bounded_parallel_state/lab.md`](1.6_bounded_parallel_state/lab.md). Live and Colab runs pending. Source mapping: File self-declares an invented "1.6C" section — ignore; canonical target is plain 1.6. |
| 1.7A | Part_01_Chapter_1.7_Labs.md | **draft** | Build a schema-checked knowledge graph from vendor filings and flag conflicts of interest by four-hop traversal, see [`labs/1.7A_conflict_of_interest_graph/lab.md`](1.7A_conflict_of_interest_graph/lab.md). Live and Colab runs pending. Source mapping: Ambiguous — file covers 1.7A or 1.7B, never specifies which. |
| 1.7B | Part_01_Chapter_1.7_Labs.md | **draft** | Build text-only, graph-only, and hybrid contexts for a grant-ethics assistant and measure which questions need the graph, see [`labs/1.7B_hybrid_context_builder/lab.md`](1.7B_hybrid_context_builder/lab.md). Live and Colab runs pending. Source mapping: Ambiguous — same file as 1.7A; never specifies which. |
| 1.8 | Part_01_Chapter_1.8_Lab.md | **draft** | Replay six autoscaler configurations against a deadline-day spike and audit the launch manifest, see [`labs/1.8_autoscaler_replay_audit/lab.md`](1.8_autoscaler_replay_audit/lab.md). Live and Colab runs pending. Source mapping: Clean mapping. |

### Part 2

| Chapter ID | Existing example file(s) | Current maturity | Notes |
|---|---|---|---|
| 2.1 | Part_02_Chapter_2.10_Lab.md | **draft** | Rank five agent frameworks for eight proposals with a chapter-cited matrix, test weight sensitivity, and spike whether a "linear" workflow needs a loop, see [`labs/2.1_framework_selection_scorecard/lab.md`](2.1_framework_selection_scorecard/lab.md). Live and Colab runs pending. Source mapping: Unreliable target — see footnote †. |
| 2.2 | Part_02_Chapter_2.7_Labs.md; Part_02_Chapter_2.10_Lab.md | **draft** | Build a LangGraph agent that repairs a library fine rule, escalates when tests conflict, and forks from a checkpoint to retry with a hint, see [`labs/2.2_rule_repair_graph/lab.md`](2.2_rule_repair_graph/lab.md). Live and Colab runs pending. Source mapping: Part_02_Chapter_2.7_Labs.md: filename says 2.7, but content is entirely about 2.2 — clean *content* mapping despite the filename. Part_02_Chapter_2.10_Lab.md: unreliable target, see footnote †. |
| 2.3 | Part_02_Chapter_2.10_Lab.md | **draft** | Fix a LangChain permit-desk agent so its tool descriptions steer selection, tool failures are recoverable, and follow-ups remember the conversation, see [`labs/2.3_permit_desk_agent/lab.md`](2.3_permit_desk_agent/lab.md). Live and Colab runs pending. Source mapping: Unreliable target — see footnote †. |
| 2.4 | Part_02_Chapter_2.10_Lab.md | **draft** | Run one public-notice job through a model-led group chat and a gated task crew, then compare calls, variation and shipped quality, see [`labs/2.4_groupchat_vs_crew/lab.md`](2.4_groupchat_vs_crew/lab.md). Live and Colab runs pending. Source mapping: Unreliable target — see footnote †. |
| 2.5 | Part_02_Chapter_2.10_Lab.md | **draft** | Build a mini plugin kernel that routes permit requests, enforcing which functions a model may call, see [`labs/2.5_plugin_kernel_router/lab.md`](2.5_plugin_kernel_router/lab.md). Live and Colab runs pending. Source mapping: Unreliable target — see footnote †. |
| 2.6 | Part_02_Chapter_2.10_Lab.md | **draft** | Build a dispatcher that validates and safely executes model-proposed tool calls, natively or via prompted JSON, see [`labs/2.6_tool_call_dispatcher/lab.md`](2.6_tool_call_dispatcher/lab.md). Live and Colab runs pending. Source mapping: Unreliable target — see footnote †. |
| 2.7 | none | **draft** | Route charts, images and audio into one text index and check every citation and number, see [`labs/2.7_ground_to_text_index/lab.md`](2.7_ground_to_text_index/lab.md). Live and Colab runs pending. Source mapping: Not to be confused with Part_02_Chapter_2.7_Labs.md, whose *content* maps to 2.2, not 2.7 — see the 2.2 row. |
| 2.8 | none | **draft** | Build a retry-and-fallback ladder that classifies errors, backs off with jitter, and labels degraded answers, see [`labs/2.8_retry_fallback_ladder/lab.md`](2.8_retry_fallback_ladder/lab.md). Live and Colab runs pending. |
| 2.9 | none | **draft** | Parse a Server-Sent Events stream split anywhere, time the first token, say how each stream ended, and compare batch with streaming, see [`labs/2.9_sse_stream_reader/lab.md`](2.9_sse_stream_reader/lab.md). Live and Colab runs pending. |

† **Part_02_Chapter_2.10_Lab.md** has no reliable canonical target: its filename says "2.10", its own H1 heading says "2.11", and its own metadata says "Chapter 2.1-2.6" — none of these are trustworthy, and neither "2.10" nor "2.11" is a canonical chapter ID. It is listed against 2.1–2.6 (its own claimed range) only so a reviewer checking any of those chapters knows to look at it; treat it as unmapped and salvage content from it only after manual confirmation of relevance to the specific chapter.

### Part 3

| Chapter ID | Existing example file(s) | Current maturity | Notes |
|---|---|---|---|
| 3.1A | none | **draft** | Run recorded agent versions over 50 labelled city-services questions and gate each against the baseline: APPROVE, BLOCK or HUMAN_REVIEW, see [`labs/3.1A_offline_eval_harness/lab.md`](3.1A_offline_eval_harness/lab.md). Live and Colab runs pending. |
| 3.1B | none | **draft** | Write a discount-policy checker and baseline gate, then fix its GitHub Actions workflow so it blocks a regressing pull request, see [`labs/3.1B_custom_metric_quality_gate/lab.md`](3.1B_custom_metric_quality_gate/lab.md). Live and Colab runs pending. |
| 3.1C | none | not started | |
| 3.2 | none | **draft** | Measure how often agent outcomes and LLM-judge verdicts flip on identical re-runs, then compute pass^k, a paired interval and trials needed, see [`labs/3.2_repeated_trial_reliability/lab.md`](3.2_repeated_trial_reliability/lab.md). Live and Colab runs pending. |
| 3.3 | none | **draft** | Score a web agent on a simulated permit portal by final state, policies, milestones, and evidence-backed multi-hop answers, see [`labs/3.3_web_multihop_scorer/lab.md`](3.3_web_multihop_scorer/lab.md). Live and Colab runs pending. |
| 3.4 | none | **draft** | Pick a help-desk assistant's configuration from a simulated 72-configuration sweep using the elbow, the Pareto front, SLA limits and a holdout check, see [`labs/3.4_pareto_config_tuner/lab.md`](3.4_pareto_config_tuner/lab.md). Live and Colab runs pending. |
| 3.5 | none | **draft** | Curate router logs into a few-shot pool, select similar examples, and pick a prompt on a dev set before testing it once, see [`labs/3.5_fewshot_prompt_optimizer/lab.md`](3.5_fewshot_prompt_optimizer/lab.md). Live and Colab runs pending. |
| 3.6 | none | **draft** | Rebuild six refund-agent traces and find each run's first faulty step, how far it spread, and which errors were handled, see [`labs/3.6_trace_root_cause_analyzer/lab.md`](3.6_trace_root_cause_analyzer/lab.md). Live and Colab runs pending. |
| 3.7 | none | **draft** | Lint a benefits assistant's tool catalog, add semantic checks to its call log, rank documentation fixes, and test them by live ablation, see [`labs/3.7_tool_contract_audit/lab.md`](3.7_tool_contract_audit/lab.md). Live and Colab runs pending. |
| 3.8 | none | **draft** | Score 20 recorded refund-agent runs for path match, grounded parameters and recovery, and decide which of two equally successful versions may issue refunds, see [`labs/3.8_action_accuracy_scorecard/lab.md`](3.8_action_accuracy_scorecard/lab.md). Live and Colab runs pending. |
| 3.9 | none | **draft** | Audit an eligibility agent's reasoning traces step by step and find right answers reached for wrong reasons, see [`labs/3.9_reasoning_trace_auditor/lab.md`](3.9_reasoning_trace_auditor/lab.md). Live and Colab runs pending. |
| 3.10 | none | **draft** | Score four recorded agent configurations by cost per successful task, find wasted steps, and reject cheap setups that lose accuracy, see [`labs/3.10_cost_per_success_scorecard/lab.md`](3.10_cost_per_success_scorecard/lab.md). Live and Colab runs pending. |

### Part 4

| Chapter ID | Existing example file(s) | Current maturity | Notes |
|---|---|---|---|
| 4.1 | Part_04_Chapter_4.1_Labs1.md; Part_04_Chapter_4.1_Labs2.md | **draft** | Build a lossless work queue, replayable consumer offsets and histogram percentiles for a document-intake agent fleet, then decide when to page, see [`labs/4.1_message_backbone_metrics/lab.md`](4.1_message_backbone_metrics/lab.md). Live and Colab runs pending. Source mapping: Labs1 is a clean mapping to 4.1. Labs2 is broader — its mini-labs touch 4.1 through 4.5. |
| 4.2 | Part_04_Chapter_4.1_Labs2.md | **draft** | Build a canary rollout controller that rolls back, waits or promotes agent prompt releases, and compare three rollout policies, see [`labs/4.2_canary_rollout_controller/lab.md`](4.2_canary_rollout_controller/lab.md). Live and Colab runs pending. Source mapping: Filed under 4.1, but contains a mini-lab touching this chapter — broader than one chapter; check for salvageable content specific to 4.2. |
| 4.3 | Part_04_Chapter_4.1_Labs2.md | **draft** | Preflight-check an agent's Kubernetes bundle for resources, probes for a slow model load, GPU quota and rollout settings, see [`labs/4.3_manifest_preflight_check/lab.md`](4.3_manifest_preflight_check/lab.md). Live and Colab runs pending. Source mapping: Same situation as 4.2, for 4.3. |
| 4.4 | Part_04_Chapter_4.1_Labs2.md | **draft** | Profile a permit-desk agent, link GPU idle time to its phases, and accept a speed-up only if it beats run-to-run noise, see [`labs/4.4_agent_latency_profiler/lab.md`](4.4_agent_latency_profiler/lab.md). Live and Colab runs pending. Source mapping: Same situation as 4.2, for 4.4. |
| 4.5 | Part_04_Chapter_4.1_Labs2.md | **draft** | Write a NIM client that switches endpoints by configuration, waits for readiness and diagnoses broken deployments, see [`labs/4.5_nim_endpoint_client/lab.md`](4.5_nim_endpoint_client/lab.md). Live and Colab runs pending. Source mapping: Same situation as 4.2, for 4.5. |
| 4.6 | Part_04_Chapter_4.6.md | **draft** | Compute serving memory budgets and pick TensorRT-LLM configurations for three workloads from a synthetic benchmark ledger, see [`labs/4.6_trtllm_config_recommender/lab.md`](4.6_trtllm_config_recommender/lab.md). Live and Colab runs pending. Source mapping: File self-declares an invented "4.6B" — ignore; canonical target is plain 4.6. |
| 4.7 | none | **draft** | Route an agent fleet by live load through a crash, cache its tool calls without stale answers, and size GPU replicas from a batching table, see [`labs/4.7_replica_router_tool_cache/lab.md`](4.7_replica_router_tool_cache/lab.md). Live and Colab runs pending. |

### Part 5

| Chapter ID | Existing example file(s) | Current maturity | Notes |
|---|---|---|---|
| 5.1 | none | **draft** | Score direct, zero-shot and few-shot chain-of-thought prompts and pick the cheapest accurate mode per question type, see [`labs/5.1_cot_mode_scorecard/lab.md`](5.1_cot_mode_scorecard/lab.md). Live and Colab runs pending; the recorded study is a labelled placeholder. |
| 5.2 | none | **draft** | Build Tree-of-Thought search controllers for the Game of 24, count model calls, and measure how often the rater prunes the right answer, see [`labs/5.2_tot_search_controller/lab.md`](5.2_tot_search_controller/lab.md). Live and Colab runs pending. |
| 5.3 | none | **draft** | Build a voter that normalizes sampled answers, weighs votes, stops sampling early and escalates weak agreement, see [`labs/5.3_self_consistency_voter/lab.md`](5.3_self_consistency_voter/lab.md). Live and Colab runs pending. |
| 5.4 | none | **draft** | Build a hierarchical task network planner that checks model-proposed plans and repairs only the failed subtree, see [`labs/5.4_htn_planner_repair/lab.md`](5.4_htn_planner_repair/lab.md). Live and Colab runs pending. |
| 5.5 | none | **draft** | Build a seeded Monte Carlo tree search that plans a maintenance window, tune its exploration constant, and try a model as value estimator, see [`labs/5.5_mcts_window_planner/lab.md`](5.5_mcts_window_planner/lab.md). Live and Colab runs pending. |
| 5.6 | none | **draft** | Build A* search with a heuristic audit, then replan a technician's route as roads close, see [`labs/5.6_astar_replan_router/lab.md`](5.6_astar_replan_router/lab.md). Live and Colab runs pending. |
| 5.7 | none | **draft** | Rank, filter and merge past incidents, then check whether recall changes a triage copilot's first check, see [`labs/5.7_episode_recall_ranker/lab.md`](5.7_episode_recall_ranker/lab.md). Live and Colab runs pending. |
| 5.8 | none | **draft** | Merge extracted IT-policy facts into a store with provenance and validity intervals, answer point-in-time questions and flag stale facts, see [`labs/5.8_versioned_fact_store/lab.md`](5.8_versioned_fact_store/lab.md). Live and Colab runs pending. |
| 5.9 | none | **draft** | Build a token-budgeted working-memory manager and compare four history strategies on a 40-turn help-desk session, see [`labs/5.9_working_memory_manager/lab.md`](5.9_working_memory_manager/lab.md). Live and Colab runs pending. |
| 5.10 | none | **draft** | Triage grant applications by expected utility (approve, request documents or escalate), stress-test each decision and compare with a fixed threshold, see [`labs/5.10_expected_utility_triage/lab.md`](5.10_expected_utility_triage/lab.md). Live and Colab runs pending. |
| 5.11 | none | **draft** | Build a forward-chaining rule engine with explanations and a validator, then use it to review model-translated policy rules, see [`labs/5.11_rule_engine_validator/lab.md`](5.11_rule_engine_validator/lab.md). Live and Colab runs pending. |
| 5.12 | none | **draft** | Train a seeded Q-learning agent to route fictional permit cases, then catch a progress bonus that teaches it to bounce them, see [`labs/5.12_qlearning_reward_shaping/lab.md`](5.12_qlearning_reward_shaping/lab.md). Live and Colab runs pending. |
| 5.13 | none | **draft** | Build an arbiter that routes refund requests between rules, a scorer and a model, then compare five designs, see [`labs/5.13_hybrid_refund_arbiter/lab.md`](5.13_hybrid_refund_arbiter/lab.md). Live and Colab runs pending. |

### Part 6

| Chapter ID | Existing example file(s) | Current maturity | Notes |
|---|---|---|---|
| 6.1A | none | **draft** | Fuse keyword search with an embedding stand-in by Reciprocal Rank Fusion and choose the weight by recall@3 and MRR@3, see [`labs/6.1A_hybrid_rrf_retriever/lab.md`](6.1A_hybrid_rrf_retriever/lab.md). Live and Colab runs pending. |
| 6.1C | none | not started | |
| 6.2A | none | **draft** | Measure a teaching HNSW index against exact search, then choose flat or HNSW, M and per-class ef from recall, cost and memory, see [`labs/6.2A_ann_index_selection/lab.md`](6.2A_ann_index_selection/lab.md). Colab run pending. |
| 6.2B | none | **draft** | Size a vector database cluster and gate an embedding-model cutover (parity, recall, latency and memory) behind an alias, see [`labs/6.2B_vectordb_sizing_cutover/lab.md`](6.2B_vectordb_sizing_cutover/lab.md). Colab run pending. |
| 6.3A | none | **draft** | Build a nightly stage that cleans five source types, drops duplicates and plans only real changes using content hashes, see [`labs/6.3A_incremental_extract_transform/lab.md`](6.3A_incremental_extract_transform/lab.md). Live and Colab runs pending. |
| 6.3B | none | **draft** | Make a nightly knowledge-base loader survive crashes, updates, deletes and a malformed chunk, see [`labs/6.3B_crash_safe_loader/lab.md`](6.3B_crash_safe_loader/lab.md). Live and Colab runs pending. |
| 6.3C | Part_06_Chapter_6.3C_ETL_Practice.md | not started | Clean mapping; richest legacy file in the set. |
| 6.4 | none | **draft** | Build a fail-closed quality gate for a help-desk knowledge base and show how it changes the agent's answers, see [`labs/6.4_kb_quality_gate/lab.md`](6.4_kb_quality_gate/lab.md). Live and Colab runs pending. |
| 6.4B | Part_06_Chapter_6.4B_Data_Quality_Practice.md | not started | Clean mapping. |
| 6.5 | none | **draft** | Score a grant help-desk RAG service from its logs and trace each failure to retrieval or generation, see [`labs/6.5_rag_readiness_scorecard/lab.md`](6.5_rag_readiness_scorecard/lab.md). Live and Colab runs pending. |
| 6.5B | Part_06_Chapter_6.5B_Production_RAG_Practice.md | not started | Clean mapping. |
| 6.6A | Part_06_Chapter_6.6A_Reranking_Implementation.md | not started | Clean mapping. |
| 6.6 | none | **draft** | Decompose compound GPU help-desk questions, route the simple ones, and compare coverage, latency and model calls, see [`labs/6.6_query_decomposition_router/lab.md`](6.6_query_decomposition_router/lab.md). Live and Colab runs pending. |
| 6.6C | Part_06_Chapter_6.6C_Advanced_Retrieval_Practice.md | not started | Clean mapping. |

### Part 7

| Chapter ID | Existing example file(s) | Current maturity | Notes |
|---|---|---|---|
| 7.1A | none | **draft** | Verify speculative-decoding drafts, price the speedup against lost batch size, and measure prompt-lookup acceptance on grounded versus open traffic, see [`labs/7.1A_spec_decode_advisor/lab.md`](7.1A_spec_decode_advisor/lab.md). Live and Colab runs pending. |
| 7.1B | none | **draft** | Write Colang rails for a parks assistant and trace which requests reach the model, see [`labs/7.1B_colang_rails_engine/lab.md`](7.1B_colang_rails_engine/lab.md). Live and Colab runs pending. |
| 7.2A | Part_07_Chapter_7.2A_Local_Development.md | not started | Clean mapping. |
| 7.2 | none | **draft** | Replay an hour of synthetic NIM and GPU scrapes, build reset-safe rates, a bucket P95 and an alert evaluator, and judge which pages were right, see [`labs/7.2_nim_metrics_alert_replay/lab.md`](7.2_nim_metrics_alert_replay/lab.md). Colab run pending. |
| 7.3 | none | **draft** | Profile a grant-desk agent workflow, rank caching against parallelizing and re-profile to check each saving (the NVIDIA toolkit the chapter names was deprecated in October 2026), see [`labs/7.3_workflow_profile_advisor/lab.md`](7.3_workflow_profile_advisor/lab.md). Live and Colab runs pending. |
| 7.4 | none | **draft** | Build a standard-library INT8 and FP8 bench showing how outlier channels, calibration method and calibration data decide whether a quantized router passes a 1-point accuracy gate, see [`labs/7.4_quantization_error_bench/lab.md`](7.4_quantization_error_bench/lab.md). Colab run pending. |
| 7.5 | none | **draft** | Score a water-utility voice agent's word error rate, word boosting and streaming latency on six synthetic calls, see [`labs/7.5_voice_turn_scorecard/lab.md`](7.5_voice_turn_scorecard/lab.md). Live and Colab runs pending. |
| 7.6 | none | **draft** | Validate MIG layouts, place profiles and pack a fictional agent fleet onto A100 80GB GPUs with a spare, see [`labs/7.6_mig_partition_planner/lab.md`](7.6_mig_partition_planner/lab.md). Live, Colab and hardware runs pending. Source mapping: See footnote ‡ re: Part_07_Chapter_7.7_Labs_Practice.md. |

‡ **Part_07_Chapter_7.7_Labs_Practice.md** is unmapped: "7.7" is not a canonical chapter ID — Part 7 stops at 7.6. It is not listed against 7.6 or any other row above because there is no basis for assuming it belongs to 7.6 specifically; treat any content in it as salvageable only after manual review determines which chapter, if any, it actually belongs to.

### Part 8

| Chapter ID | Existing example file(s) | Current maturity | Notes |
|---|---|---|---|
| 8.1 | none | **draft** | Trace a help-desk agent and find what really drives its P95 latency, see [`labs/8.1_latency_trace_report/lab.md`](8.1_latency_trace_report/lab.md). Live and Colab runs pending. |
| 8.2A | none | **draft** | Classify agent failures, alert on burn rate and gate releases across a synthetic month, including lost telemetry, see [`labs/8.2A_agent_error_budget_monitor/lab.md`](8.2A_agent_error_budget_monitor/lab.md). Live and Colab runs pending. |
| 8.2B | none | **draft** | Build a circuit breaker, then keep guardrail blocks out of it by routing safety and infrastructure errors separately, see [`labs/8.2B_circuit_breaker/lab.md`](8.2B_circuit_breaker/lab.md). Live and Colab runs pending. The legacy file Part_08_Chapter_8.2B_Labs.md is **superseded** by this reference lab (built from scratch, not derived from the legacy file) and should not be used as a salvage source. |
| 8.3 | none | **draft** | Price model calls with prompt caching, then build a per-tenant budget guard that forecasts spend, alerts and blocks calls before they run, see [`labs/8.3_token_budget_ledger/lab.md`](8.3_token_budget_ledger/lab.md). Live and Colab runs pending. |
| 8.4 | none | **draft** | Score three help-line releases on balanced ranges, catching a gamed completion rate and a traffic-mix reversal, see [`labs/8.4_balanced_release_scorecard/lab.md`](8.4_balanced_release_scorecard/lab.md). Live and Colab runs pending. |

### Part 9

| Chapter ID | Existing example file(s) | Current maturity | Notes |
|---|---|---|---|
| 9.1 | none | **draft** | Build a layered output filter that redacts personal data instead of blocking answers, and measure it on 30 labeled replies, see [`labs/9.1_layered_output_filter/lab.md`](9.1_layered_output_filter/lab.md). Live and Colab runs pending. |
| 9.2 | none | **draft** | Put a policy enforcement point between a billing agent and its tools so planted instructions, split credits and stale approvals cannot execute, see [`labs/9.2_action_policy_enforcer/lab.md`](9.2_action_policy_enforcer/lab.md). Live and Colab runs pending. |
| 9.3 | none | **draft** | Build a teaching sandbox (not a security boundary) that records and explains every run, using shipped sample programs only, see [`labs/9.3_sandbox_runner_audit/lab.md`](9.3_sandbox_runner_audit/lab.md). Live and Colab runs pending. |
| 9.4 | none | **draft** | Audit a synthetic grant-screening score across two groups, compare cutoff policies, and run a paired-prompt test without overclaiming, see [`labs/9.4_fairness_audit_card/lab.md`](9.4_fairness_audit_card/lab.md). Live and Colab runs pending. |
| 9.5 | none | **draft** | Build a bounded, fail-closed critique-and-revise loop over a written constitution and measure over-refusal against unsafe compliance, see [`labs/9.5_constitution_critique_revise/lab.md`](9.5_constitution_critique_revise/lab.md). Live and Colab runs pending. |
| 9.6 | none | **draft** | Guard a cost-cutting purchasing agent with value red lines, monitor drift, and check a model-written briefing, see [`labs/9.6_value_guard_drift_monitor/lab.md`](9.6_value_guard_drift_monitor/lab.md). Live and Colab runs pending. |
| 9.7 | none | **draft** | Gate, export, erase and check one person's data across an agent's memory, including derived digests and indexes, see [`labs/9.7_subject_rights_service/lab.md`](9.7_subject_rights_service/lab.md). **Pending maintainer review before any pilot** (teaching simplification of the law, not legal advice). Live and Colab runs pending. |
| 9.8 | none | **draft** | Validate an AI risk register, score residual risk from readings, report ISO/IEC 42001 and EU AI Act gaps, and triage model-proposed risks, see [`labs/9.8_risk_register_crosswalk/lab.md`](9.8_risk_register_crosswalk/lab.md). Live and Colab runs pending. |

### Part 10

| Chapter ID | Existing example file(s) | Current maturity | Notes |
|---|---|---|---|
| 10.1 | none | **draft** | Build an inspection-booking dialogue manager that clarifies, confirms before acting, and hands off to a person, see [`labs/10.1_clarifying_dialogue_manager/lab.md`](10.1_clarifying_dialogue_manager/lab.md). Live and Colab runs pending. |
| 10.2 | none | **draft** | Decide when an assistant should interrupt, defer, batch or stay quiet, and check it on a replayed week, see [`labs/10.2_proactive_alert_policy/lab.md`](10.2_proactive_alert_policy/lab.md). Live and Colab runs pending. |
| 10.3A | none | **draft** | Train a Bradley-Terry reward model on synthetic annotator preferences, flag a careless annotator, and watch true quality peak, then fall, as you optimize harder, see [`labs/10.3A_pairwise_reward_model/lab.md`](10.3A_pairwise_reward_model/lab.md). **AI-labeler pass mark pending maintainer review.** Live and Colab runs pending. |
| 10.3B | none | not started | |
| 10.4 | none | **draft** | Measure whether human review of an agent actually catches errors, and compare oversight modes, see [`labs/10.4_oversight_mode_scorecard/lab.md`](10.4_oversight_mode_scorecard/lab.md). Live and Colab runs pending. |
| 10.5 | none | **draft** | Raise, lower and stop a six-agent fleet's autonomy on audit evidence, keep the ledger, and check an AI-drafted brief, see [`labs/10.5_autonomy_level_controller/lab.md`](10.5_autonomy_level_controller/lab.md). Live and Colab runs pending. |
| 10.6 | none | not started | No separate lab is planned: see labs [10.4](10.4_oversight_mode_scorecard/lab.md) and [10.5](10.5_autonomy_level_controller/lab.md). Drift statistics, the data flywheel, and explanations are not graded. |

### Summary

94 chapters total. 10 are `not started`. 84 chapters are at `draft`; their rows above link each lab. None are yet `piloted` or `stable`. The 17 legacy files remain at `example` stage as source material only; they are not chapter-maturity entries themselves (per Section 1, they don't count as coverage). A chapter they touch shows `draft` only where a new lab has been built for it; 6.3C, 6.4B, 6.5B, 6.6A, 6.6C and 7.2A still show `not started`.

## 6. Citation convention

A lab states which chapter knowledge items it reinforces in its front-matter `knowledge_items` field: a list where each entry is the **canonical chapter ID**, a colon, and a **short phrase naming the specific knowledge item(s)** — in the same style as the knowledge items enumerated per chapter in `cert_mapping/*.csv` (the H/M/L/N-rated rows), so a reviewer can locate the matching item in that chapter's row without guessing. This is deliberately more specific than restating the chapter title: "8.2B: resilience patterns" is not a valid entry; "8.2B: circuit breaker state machine (CLOSED/OPEN/HALF_OPEN) and failure-threshold tuning" is.

Every learning objective in the lab must trace to at least one `knowledge_items` entry, at least one section of the lab body that practices it, and at least one line of the Self-Check that verifies it. This three-way link is recorded explicitly in the lab's closing "Citation: Objectives → Practice → Check" table (see `LAB_TEMPLATE.md`).

**Worked example (chapter 8.2B):**

```yaml
chapter: "8.2B"
knowledge_items:
  - "8.2B: circuit breaker state machine (CLOSED/OPEN/HALF_OPEN) and transition conditions"
  - "8.2B: failure-threshold and sliding-window tuning for trip/reset behavior"
```

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Implement OPEN-state fast-fail rejection and timed transition to HALF_OPEN | 8.2B: circuit breaker state machine (CLOSED/OPEN/HALF_OPEN) and transition conditions | "You Do" TODO 1, lab.md | `test_lab.py::TestOpenState` (`test_open_state_rejects_calls_without_running_them`, `test_open_state_transitions_to_half_open_after_timeout`) |
| Implement HALF_OPEN single-trial dispatch and reset-to-CLOSED on success / reopen on failure | 8.2B: failure-threshold and sliding-window tuning for trip/reset behavior | "You Do" TODOs 2-3, lab.md | `test_lab.py::TestHalfOpenState` (`test_half_open_success_resets_to_closed`, `test_half_open_failure_reopens_circuit`, `test_half_open_rejects_concurrent_trial`) |

## 7. A note on this scheme

This maturity ladder and chapter status table are new as of this pass — the table in Section 5 was populated by hand from the files present in `labs/` at the time of writing, cross-referenced against the canonical chapter list in `cert_mapping/README.md`. It will drift as real labs get written and as legacy files are replaced or removed. Future audits should re-run Section 5 from the actual files present in `labs/` rather than trust this snapshot indefinitely — treat this table as a starting baseline, not a live source of truth.
