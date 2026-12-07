---
title: "Build a Portable NIM Client That Switches Endpoints by Configuration, Waits for Readiness, and Diagnoses Broken Deployments"
chapter: "4.5"
knowledge_items:
  - "4.5: NIM exposes OpenAI-compatible endpoints, so agent code moves between hosted and self-hosted NIM by changing only base URL, model, and key"
  - "4.5: NIM health endpoints, liveness versus readiness while the model loads, as used by Kubernetes probes and production validation"
  - "4.5: NIM deployment failure modes and their symptoms: authentication failures (401), port-mapping mismatches that leave the endpoint unreachable, wrong model names, and requests sent before the model is ready"
  - "4.5: NIM profile system, with profiles tied to GPU type, GPU count, precision, and a latency or throughput objective, and why the default may not fit the hardware"
prerequisites:
  - "Chapter 4.5 read first (NVIDIA NIM sections and Worked Example 1); Lab 2.6 helps but is not required"
  - "Comfortable reading Python functions, dataclasses, dicts, and HTTP status codes"
  - "A Google account for Colab (no key needed for any graded part); optional: a free NVIDIA API key from build.nvidia.com saved in Colab Secrets as NVIDIA_API_KEY"
learning_objectives:
  - "Resolve a hosted, self-hosted, or local NIM endpoint from configuration with environment overrides and validation, so the agent code never changes"
  - "Gate traffic on readiness by polling liveness and readiness, waiting while the model loads, failing fast when nothing answers, and stopping at a timeout"
  - "Run a preflight that turns status codes and connection errors into named, actionable findings and checks one smoke completion against the OpenAI response contract"
  - "Run one unchanged agent against a local NIM stand-in and the hosted NIM API, and choose a NIM profile that fits a given GPU"
estimated_lab_time: "35-45 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit and in the We Do 2 SDK cell; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 4.5: Portable NIM Client

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/4.5_nim_endpoint_client/lab.ipynb)

> **Synthetic data only.** GrantDesk, the State Grants Office, its FAQ, and its
> host names are made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Point the same agent at a hosted, self-hosted, or local NIM endpoint by
   changing configuration only, and reject configuration that cannot work.
2. Let traffic through only when the model is ready: wait while it loads, give up
   quickly when nothing answers, and always stop at a timeout.
3. Turn status codes and connection errors into named findings that say who fixes
   what, and check one test reply against the OpenAI response format.
4. Run one unchanged agent against a NIM stand-in and NVIDIA's hosted API, and
   pick a NIM profile that fits a given GPU.

## Scenario

You are on the platform team for *GrantDesk*, a fictional state grants help
assistant. It was prototyped against NVIDIA's hosted NIM API. Next quarter it
moves to a NIM container in your own cluster, so applicant questions never leave
your network. Leadership wants two promises: the move is a configuration change,
not a rewrite, and the agent never sends traffic to a model that is still loading
or misconfigured. The last team to try this lost a day to a "dead" NIM that was
only listening on the wrong port.

Your test NIM is a stand-in with a NIM's HTTP API; Colab's built-in model
answers.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. The chat steps also need one model backend (a
free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, the
chat steps print `SKIP` and everything graded still works.

```bash
cd labs/4.5_nim_endpoint_client
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

**Optional hosted cell.** It sends prompts to NVIDIA, so use only the synthetic
questions. NVIDIA offers its free hosted endpoints for prototyping and directs
production use to NVIDIA AI Enterprise (read on 2026-12-07; check the current
terms for your case).

**What is real here and what is not.** The files `nim_env.py` and `nim_views.py`
are provided; you do not edit them.

- The stand-in (`NimStub`) serves the route names a NIM documents:
  `/v1/health/live`, `/v1/health/ready`, `/v1/models`, `/v1/metadata`, and
  `/v1/chat/completions`. Its JSON bodies are simplified, and no GPU or NIM runs.
- The stand-in records `max_tokens` but does not apply it. A real NIM does.
- The three catalog entries:

| Name | Base URL | Model | Auth | Health routes |
|---|---|---|---|---|
| `hosted` | `https://integrate.api.nvidia.com/v1` | `nvidia/nemotron-3.5-lightning-30b-a3b` | bearer key | none used |
| `selfhosted` | `http://nim-llm.grantdesk.internal:8000/v1` (made up) | `meta/llama-3.1-8b-instruct` | none | NIM |
| `stub` | `http://nim-stub.internal:8000/v1` (in-process) | `meta/llama-3.1-8b-instruct` | none | NIM |

Model names go out of date, which is one more reason they belong in configuration.
The hosted entry uses a model that was listed on build.nvidia.com on 2026-12-07; if
your hosted row shows `MODEL_NOT_SERVED` or `HTTP_ERROR` 410, the catalog has
changed: pick another model there and change the one `HOSTED_MODEL` line in
`nim_env.py`.
NVIDIA AI Enterprise lifecycle notices also say the Production Branch container
built only for Llama 3.1 8B reaches end of support in January 2027, and point users
to the model-free NIM.

## We Do: what a NIM gives you

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, then `import labkit` and
`llm = labkit.connect(required=False)`).

**Step 1: tour a NIM's API.** Run `tour_stub(llm)`. The simulated model takes 12 s
to load: liveness answers 200 at once, readiness answers 503 until the model is
loaded. Then it prints `/v1/models`, `/v1/metadata` (including the active
profile), and one GrantDesk reply as raw JSON and parsed.
*Why this matters:* "live" means the process is up. "Ready" means the model can
answer. A running container is not a ready model.

**Step 2: same code, two clients.** Run `serve_and_sdk_demo(llm)`. It serves the
stand-in on your own machine (`127.0.0.1`, a free port) and asks the same question
through the official `openai` SDK and through the lab's `NimClient`.
*Why this matters:* this is the chapter's "no code changes" claim, observed. The
SDK needs only a `base_url`, a model name, and a placeholder key.

**Step 3: pick a profile.** First predict which profile the table will choose for
one T4 GPU (16 GB). Then run `show_profiles()`.
*Why this matters:* a profile fixes precision and parallelism for a GPU type and
count. A profile that fits may still miss your goal: look at the single H100 asked
for throughput. These profile names are invented for the lab, in the style the
chapter describes. Current NIM images list their own (for example
`vllm-bf16-tp1-pp1`) and pick one automatically from the GPUs they detect, which
need not be the one you wanted: run `list-model-profiles` in the container, and
check `/v1/metadata` to see which one is active.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
13 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. You may add helper functions.

- **TODO 1, `resolve_endpoint(name=None, env=None, catalog=ENDPOINTS)`.** Return
  an `EndpointConfig(name, base_url, model, auth, health)`.
  - `env` defaults to `os.environ`. A `name` of `None` means
    `env.get("NIM_ENDPOINT") or "stub"`.
  - A name that is not in the catalog raises
    `ConfigError("unknown endpoint 'prod'; choose one of: hosted, selfhosted, stub")`
    (the names in alphabetical order).
  - Copy the catalog entry; never change `catalog`. A `NIM_BASE_URL` or
    `NIM_MODEL` that is not blank overrides the entry.
  - Clean the URL: strip spaces, then trailing `/`. Then check, in this order:
    it starts with `http://` or `https://`, else
    `ConfigError(f"base_url must start with http:// or https://: {url}")`; and it
    ends with `/v1`, else `ConfigError(f"base_url must end with /v1: {url}")`.
    The `/v1` rule is NIM's; other providers use other paths.
- **TODO 2, `wait_until_ready(client, timeout_s=180.0, interval_s=5.0, clock=..., sleep=...)`.**
  Use only the `clock` and `sleep` you are given, so tests can run in no time.
  - Raise `ValueError` if `timeout_s` or `interval_s` is 0 or less.
  - If `client.config.health` is `"none"` (hosted), return
    `ReadyReport("SKIPPED", 0.0, 0, [])` with no request and no sleep.
  - One probe: `client.get("/health/live", timeout=5)`. A `TransportError` means
    `UNREACHABLE`; a status other than 200 means `DOWN`. Otherwise call
    `/health/ready` the same way: 200 means `READY`, 503 means `LOADING`, and
    anything else, including no answer, means `DOWN`.
  - After each probe, append `(round(clock() - start, 3), state)` to the history.
    On `READY`, return `ReadyReport(state, waited_s, probes, history)`, where
    `waited_s` is that elapsed time.
  - Raise `NotReady(state, waited_s, probes, history)` after 3 `UNREACHABLE`
    probes in a row (a loading NIM still answers liveness), or once
    `clock() - start >= timeout_s`. Otherwise `sleep(interval_s)` and probe again.
- **TODO 3, `preflight(client, prompt=SMOKE_PROMPT, max_tokens=16, clock=...)`.**
  This is the chapter's production validation step as code. It returns
  `PreflightReport(ok, findings, served, latency_s, reply)`, never raises for an
  endpoint problem, and stops at the first finding.
  1. `client.get("/models")`. A `TransportError` is `TIMEOUT` when its `kind` is
     `"timeout"`, else `UNREACHABLE`. Status 401 or 403 is `AUTH`, 404 is
     `BASE_URL`, 503 is `NOT_READY`, and any other non-200 is `HTTP_ERROR`.
  2. `served` is the `id` of every entry in the body's `data` list. No `data` list
     is `CONTRACT` with detail `GET /models: missing data list`.
  3. If `client.config.model` is not in `served`, the finding is
     `MODEL_NOT_SERVED`. Stop here, without spending a model call.
  4. `client.post_json("/chat/completions", ...)` with the model, one user message
     holding `prompt`, and `max_tokens`. Time it with `clock` and round to 3
     places. Errors map as in step 1, except that a 404 here is `HTTP_ERROR`.
  5. Give a 200 body to `parse_chat`. A `ContractError` is `CONTRACT` with detail
     `str(err)`. Otherwise `ok` is true and `reply` is the reply text.

  `latency_s` stays `None` if no chat response came back, and `reply` is `None`
  whenever there is a finding. Build each finding with
  `finding(code, **fields)`; the paths come from `client.path(rel)`:

| Code | Fields to pass |
|---|---|
| `UNREACHABLE` | `host_port=client.host_port`, `detail=err.detail` |
| `TIMEOUT` | `host_port=client.host_port`, `timeout_s=client.timeout_s` |
| `AUTH`, `HTTP_ERROR` | `status`, `path` |
| `BASE_URL` | `path`, `base_url=client.config.base_url` |
| `NOT_READY` | `path` |
| `MODEL_NOT_SERVED` | `model`, `served` (the list) |
| `CONTRACT` | `detail` |

Then run `compare_endpoints(llm)` (provided). It runs your three functions on all
three catalog entries and prints one row each. The `selfhosted` host does not
exist, so expect it to give up after three probes. The notebook's optional cell
adds your NVIDIA key and runs the table again.

### Hint Ladder

**Hint 1 (Gentle):** A deployment fails at one of four layers: nothing listening,
wrong address, refused credentials, or a model not ready or not present. Which
response reveals each layer?

**Hint 2 (Moderate):**
- TODO 1: `dict(catalog[name])`, `strip`, `rstrip("/")`, `startswith`, `endswith`.
- TODO 2: a `while True` loop with a counter of `UNREACHABLE` probes in a row.
  Always measure elapsed time with `clock()`.
- TODO 3: one `status_finding(resp, path)` helper, used for both requests.

**Hint 3 (Strong):**
- TODO 1: after the name check, loop over
  `(("NIM_BASE_URL", "base_url"), ("NIM_MODEL", "model"))` and replace the entry
  only when `env.get(variable, "").strip()` is not empty.
- TODO 2, the loop body: `state = probe(); probes += 1; history.append(...)`;
  `if state == "READY": return ...`;
  `bad = bad + 1 if state == "UNREACHABLE" else 0`;
  `if bad >= 3 or clock() - start >= timeout_s: raise NotReady(...)`;
  `sleep(interval_s)`.
- TODO 3: wrap each request in `try:` with `except TransportError as err:`, then
  choose the code from `err.kind`. Write a small inner function that returns
  `PreflightReport(False, [item], served, latency, None)`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 20 tests` and `OK (skipped=2)`: all 18
      Layer 1 tests print `ok` (5 guided, 4 for TODO 1, 4 for TODO 2, 5 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, `test_live_stub_agent` passes: ready on the first probe, a
      clean preflight, and at least 2 of the 3 GrantDesk questions answered
      correctly. `test_live_hosted_nim` may be skipped; it needs an NVIDIA key.
      This counts whenever a model backend exists, which is always the case in
      Colab.
- [ ] `compare_endpoints(llm)` prints no `TODO` message. The `stub` row shows
      `READY (1 probe)`, `PASS`, and `yes`; the `selfhosted` row shows
      `NotReady UNREACHABLE (3 probes)`; the `hosted` row shows `SKIP (no key)`,
      or `SKIPPED (no probe)` and `PASS` with your key.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst cell runs the
reference solution's `report(llm)`, which prints four tables: readiness waits,
profiles, the three endpoints, and a diagnosis of seven deployments. Use those
tables and the catalog table in Setup to answer:

1. What has to change to point the same agent at NVIDIA's hosted API instead of
   the stand-in?
2. In the diagnosis table, which findings go to the platform team, and who gets
   the others?
3. With one 16 GB T4, which profile runs the model?
4. In the 12 s load trace, what would a request sent at the start have received,
   and when did the poller let traffic in?

<details>
<summary>Answers</summary>

1. Only configuration: the base URL, the model name, and the key (plus the fact
   that the hosted entry has no health routes to poll). The agent and the preflight
   are the same functions. The hosted model also needs one request field to turn
   its "thinking" off, which the provided client adds for that model name.
2. Per the owner column: UNREACHABLE, NOT_READY, and MODEL_NOT_SERVED go to the
   platform team. AUTH goes to whoever owns the key. BASE_URL and CONTRACT are
   application configuration.
3. Only `vllm-int4-awq-tp1-pp1`, the quantized one. Check answer quality at int4
   before relying on it, or use the hosted API or a larger GPU.
4. A 503: the model was not loaded until 12 s. The poller probes every 5 s, so it
   saw 503 at 0, 5, and 10 s and let traffic in at 15 s. That is why readiness,
   not liveness, admits traffic.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the diagnosis table your run printed: "Here is a table of
seven NIM deployment checks and their findings. As my platform advisor, which two
should block a production cutover, and who should be paged?"

## Independent challenge (optional, no solution provided)

1. **Kubernetes probes.** Write liveness, readiness, and startup probes for the
   self-hosted NIM, sized so that neither the 12 s nor the 240 s load in your
   readiness table gets the container restarted.
2. **Structured output.** With your NVIDIA key, call
   `client.chat(..., response_format={"type": "json_schema", ...})` on the hosted
   endpoint and check the reply with `labkit.validate`. Why could the stand-in
   pass a test that a real NIM fails?
3. **Triton batching.** Using the chapter's Triton material, explain why a vLLM
   backend leaves `max_batch_size` unset or 0.

## Key Points

- OpenAI-compatible endpoints turn the move into configuration: base URL, model,
  and key.
- Live is not ready. Admit traffic on `/v1/health/ready`, fail fast when nothing
  answers, and always keep a timeout.
- Name failures by symptom:
  - refused connection: port mapping (`NIM_SERVER_PORT`; NIM's external port is
    8000 by default);
  - 401: the API key the endpoint checks, not the NGC key used for downloads;
  - 404 on `/models`: the base URL;
  - model not listed: the model name or the deployed profile;
  - 503: still loading.
- One preflight call checks the response format before real traffic does.
- Profiles are tied to hardware. A profile that fits is not always the one you
  wanted; on the lab's 16 GB T4 only the quantized profile fits.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Resolve an endpoint from configuration | 4.5: OpenAI-compatible endpoints; switch by base URL, model, key | You Do, TODO 1 | `test_lab.py::TestTodo1ResolveEndpoint` (all 4) |
| Gate traffic on readiness | 4.5: health endpoints, liveness versus readiness | We Do, Step 1; You Do, TODO 2 | `test_lab.py::TestTodo2WaitUntilReady` (all 4) |
| Preflight with named findings and a contract check | 4.5: deployment failure modes and symptoms | You Do, TODO 3; `diagnosis_table()` | `test_lab.py::TestTodo3Preflight` (all 5); `TestGuided.test_parse_chat_rejects_broken` |
| One agent on two endpoints; choose a profile | 4.5: OpenAI-compatible endpoints; profile system | We Do, Steps 2 and 3; `compare_endpoints()` | `TestLive.test_live_stub_agent`; `TestGuided.test_profile_table`; Self-Check item 3 |

## Further reading

- NVIDIA NIM for LLMs,
  [API reference](https://docs.nvidia.com/nim/large-language-models/reference/api-reference),
  [environment variables](https://docs.nvidia.com/nim/large-language-models/reference/environment-variables),
  and
  [model profiles and selection](https://docs.nvidia.com/nim/large-language-models/deployment/model-profiles-and-selection).
- NVIDIA, [NIM for developers](https://developer.nvidia.com/nim) and the
  [API reference for the lab's hosted model](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/apireference).
- NVIDIA AI Enterprise,
  [end of life notices](https://docs.nvidia.com/ai-enterprise/lifecycle/latest/eol-notices.html).
- Kubernetes,
  [Configure Liveness, Readiness and Startup Probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/).
