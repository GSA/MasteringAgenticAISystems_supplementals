# labkit: the shared model layer for the labs

`labkit` gives every lab one small interface to a real language model. The same lab code runs on
Google Colab's free, key-free `google.colab.ai`, on a free Gemini key, on a local Ollama model, or
on a paid key, with no edits. Every lab ends by printing which backend ran and how many calls it used.

> **Synthetic data only.** Every lab uses made-up data. Do not paste agency, customer, or personal
> data into a lab, a prompt, or a notebook. Free model tiers may let the provider read and keep what
> you send (see "Keys and data" below).

## Start a lab

### 1. Google Colab (recommended, nothing to install)

Click the **Open in Colab** badge at the top of the lab's `lab.md`. The first cell clones this
repository, installs the lab's requirements, and connects:

```python
import sys, os; sys.path.insert(0, os.path.abspath("repo/labs/_kit")); os.chdir(f"repo/labs/{LAB}")
import labkit; llm = labkit.connect(needs={"text"}, call_budget=40, required=False); labkit.doctor()
```

In Colab, `labkit` picks `google.colab.ai` first: free, no key. Labs that need more (temperature
control, native tool calling, images) ask for it with `needs=...`. If plain Colab cannot provide
it, `labkit.doctor()` tells you how to add a free `GEMINI_API_KEY` in the **Secrets** panel (key
icon, left sidebar; allow the notebook to access it).

Run the self-checks in Colab with `!python3 test_lab.py` (offline) and `%run test_lab.py --live`
(real model). Colab's VM is temporary: download your `starter.py` before you close the tab.

### 2. Local (laptop, Python 3.10+)

```bash
bash labs/_kit/setup.sh                      # makes .venv and installs labkit's requirement
bash labs/_kit/setup.sh --with-ollama qwen3:4b   # optional: pull a private local model
source .venv/bin/activate
cd labs/<lab folder> && pip install -r requirements.txt
python3 test_lab.py           # Layer 1: offline, always works
python3 test_lab.py --live    # Layer 2: real model; skips cleanly if none is available
```

Locally, `labkit` uses a running Ollama server (no key, data stays on your machine), or a key from
your environment: `GEMINI_API_KEY` (free), `NVIDIA_API_KEY` (free developer key), `OPENAI_API_KEY`,
or `ANTHROPIC_API_KEY` (paid).

### 3. GitHub Codespaces

Open the repository in a Codespace (it uses `.devcontainer/devcontainer.json`), then follow the
local steps. Store keys as **Codespaces secrets**, never in a file.

## Which backend runs

`labkit.connect()` checks backends in this order and picks the first that is available and has
every capability the lab asks for. Detection never spends tokens.

| Backend | Available when | Capabilities |
|---|---|---|
| `colab_ai` | running in Colab (`google.colab.ai`) | text, stream |
| `colab_ai_ext` | experimental; **off** until kit check K-V4 passes (`LABKIT_COLAB_EXT=1` to try) | text, stream, system, temperature |
| `gemini` | `GEMINI_API_KEY` (environment or Colab Secrets) | text, stream, system, temperature, json, tools, vision |
| `ollama` | a server at `localhost:11434` with at least one model pulled | text, stream, system, temperature, json, tools (model-dependent) |
| `nvidia` | `NVIDIA_API_KEY` | text, stream, system, temperature, json, tools |
| `openai` | `OPENAI_API_KEY` | text, stream, system, temperature, json, tools, vision |
| `anthropic` | `ANTHROPIC_API_KEY` and `pip install anthropic` | text, stream, system, temperature, tools, vision |
| `claude_code` | `claude` CLI logged in; only for labs with `needs={"agent"}` and a budget of 40 or less | text, json, agent |

Settings (environment variables):

| Variable | Effect |
|---|---|
| `LAB_LLM=<backend>` | Force one backend. Fails loudly if it is unavailable or lacks a capability. |
| `LABKIT_MODEL=<model>` | Model to use on the chosen backend. |
| `LAB_NVIDIA_MODEL=<model>` | Default model for `nvidia` (else `nvidia/nemotron-3.5-lightning-30b-a3b`). |
| `LABKIT_CACHE=0` | Turn off the response cache (on by default; see below). |
| `LABKIT_CACHE_DIR=<dir>` | Cache location (default `./.labkit_cache/` in the lab folder). |
| `LAB_LIVE=1` or `--live` | Run Layer 2 (live model) tests. |
| `LAB_MODULE=solution` | Run a lab's tests against `solution.py` (`LAB_IMPL` is an accepted alias). |

Default models when `LABKIT_MODEL` is unset: `colab_ai` and `gemini` pick the newest `*flash*`
model that is not `-lite`; `ollama` picks the first pulled model in the families qwen3, qwen2.5,
llama3.2, llama3.1, mistral, gemma3; `openai` uses `gpt-5-mini`; `anthropic` uses
`claude-haiku-5-5`; `claude_code` uses the CLI's default.

**Response cache.** Re-running a cell with the same prompt and settings returns the saved reply
and spends no quota. Cache hits do not count toward the call budget. Streams, `generate_n`, and
live tests are never cached. Delete `.labkit_cache/` to start fresh.

**Call budget.** Each lab sets `call_budget`. Past it, `labkit` warns once; at twice the budget it
stops with `labkit.BudgetExceeded`, which protects your free quota from a runaway loop.

## Keys and data

- Use a **dedicated training key** with a low spend limit, and revoke it when the course ends.
  Never use agency, production, or shared credentials.
- Keep keys in **Colab Secrets** or **Codespaces secrets**, or export them in your shell. Never
  put a key in a notebook cell, a file, or git.
- Only allow Secrets access for the program's own lab notebooks: any code in a notebook can read a
  granted secret, including a copied notebook or AI-generated cells.
- `labkit` reads keys itself and never prints them. `doctor()` shows only `set` / `not set`, and
  key values are removed from every error message. `labkit` does not copy Colab secrets into
  `os.environ`, so subprocesses do not inherit them.
- Shared notebooks include their output. Turn on *Edit → Notebook settings → Omit code cell output
  when saving this notebook*.
- **Free tiers:** on unpaid Gemini API use, Google may use what you send to improve its products,
  and human reviewers may read it ([Gemini API terms](https://ai.google.dev/gemini-api/terms)).
  This is one more reason to use synthetic data only. Ollama keeps everything on your machine.
- Whether policy lets federal staff use personal accounts or keys for training was not assessed;
  check with your program before using one.

## Using a Claude subscription

Only labs that declare `needs={"agent"}` use the `claude_code` backend.

- **Allowed:** signing in to the unmodified `claude` CLI with your own subscription, including in
  Codespaces, a dev container, or Colab
  ([Claude Code legal and compliance](https://code.claude.com/docs/en/legal-and-compliance)).
- **Not allowed:** using subscription sign-in tokens in any other tool, including the Claude Agent
  SDK. Labs that use the Agent SDK require an `ANTHROPIC_API_KEY`.
- **Billing trap:** in `claude -p` mode, a set `ANTHROPIC_API_KEY` takes precedence over your
  subscription, so the API key is billed. `labkit` warns when both are present; unset the key to
  use the subscription.
- `labkit` calls `claude -p` without `--bare`, because bare mode does not use the subscription
  login. Lab folders contain no `.claude/` hooks unless the lab teaches them.
- Keep usage ordinary: a lab's few dozen calls are fine. Route large experiments to Ollama.
- In Colab or a container, sign in with the paste-code flow, or put a `CLAUDE_CODE_OAUTH_TOKEN`
  from `claude setup-token` (paid plans) in Secrets.

## API quick reference

```python
llm = labkit.connect(needs={"text"}, call_budget=40, prefer="auto", required=True)
# prefer: "auto", "private" (Ollama only), or a backend name tried first.
# required=False: returns None and prints a SKIP line instead of raising NoBackend.

llm.generate(prompt, *, system=None, max_tokens=None, temperature=None, top_p=None, cache=None)
llm.generate_json(prompt, schema, *, system=None, retries=2, cache=None)   # dict | list
llm.stream(prompt, *, system=None)            # iterator of non-empty str chunks; one call
llm.chat(messages)                            # [{"role": "system|user|assistant", "content": ...}]
llm.chat_tools(messages, tools, tool_choice=None)   # needs={"tools"}; OpenAI-format tools
llm.generate_vision(prompt, image_bytes, mime="image/png")   # needs={"vision"}
llm.generate_n(prompt, n, *, temperature=0.8)  # needs={"temperature"}; n calls, never cached
llm.last_usage    # prompt_tokens, completion_tokens, seconds, cached, estimated
llm.with_model(name)  # same backend and counters, another model
llm.models(); llm.info

labkit.doctor()   # environment, candidates, choice, reasons, fixes
labkit.report()   # "This lab ran on: <backend>/<model> · calls N · cache hits N · ~tokens ..."
labkit.usage      # session counters
labkit.extract_json(text); labkit.validate(obj, schema)   # JSON-Schema subset
labkit.openai_compatible(llm)   # {"base_url", "api_key", "model"} for frameworks, or None
labkit.adapters.langchain_chat_model(llm)   # minimal LangChain chat model (no tool binding)
labkit.text.tokenize(text); labkit.text.TfidfIndex(docs).search(q, k) / .scores(q) / .bm25(q, k)
```

Rules worth knowing:
- On backends without a system role (`colab_ai`), `system` is sent as
  `"Instructions:\n{system}\n\nTask:\n{prompt}"`, and `chat()` flattens history with `User:` and
  `Assistant:` labels.
- `temperature` on a backend that cannot set it is ignored with one warning; `top_p` there raises
  `CapabilityError`. Labs that need sampling control declare `needs={"temperature"}`.
- Tokens are estimated as `ceil(characters / 4)` when a backend reports no usage; `report()` then
  marks them with `~`.
- Errors: `BackendError` (with `.backend` and `.retryable`) and its subclasses `RateLimited`,
  `BackendTimeout`, `BackendUnavailable` (retryable), `AuthError`, `BadRequest` (`.param`); plus
  `JSONError` (`.raw`), `BudgetExceeded`, `NoBackend`, `CapabilityError`.
- Calls a framework makes through `openai_compatible()` bypass labkit's counters and budget;
  `report()` says "not counted by labkit". Cap them with the framework's own limits.
- `TfidfIndex`: weight = raw term count × `ln((1+N)/(1+df)) + 1`; score = cosine, rounded to
  6 decimals; ties broken by `doc_id`; `search` and `bm25` omit zero scores. `bm25` uses Lucene's
  idf with k1 = 1.5, b = 0.75. The tokenizer lowercases, turns punctuation into spaces, and drops
  the stopwords in `labkit.text.STOPWORDS`.

## For lab authors

- Labs that call a model list `openai==<pin from labs/_kit/requirements.txt>` in their own
  `requirements.txt` (the Colab bootstrap installs only the lab's file).
- `test_lab.py` adds `../_kit` to `sys.path`, imports the module under test with
  `labkit.testing.load_impl()`, and uses `labkit.testing.ScriptedLLM([...])` for Layer 1. It records
  `.prompts` and `.calls`, accepts every keyword the real methods take, and raises `ScriptExhausted`
  (an `AssertionError`) when its replies run out.
- Layer 2 tests get a model from `labkit.testing.live_llm(needs, call_budget)`, which returns `None`
  with a SKIP line when `--live` is not given or no backend exists. Use
  `labkit.testing.at_least(k, n, trial_fn)` for "k of n" checks.
- In Colab, `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)` runs the suite inside the
  kernel without `unittest.main()`'s `SystemExit`.
- CI (`.github/workflows/labs.yml`) runs `LAB_MODULE=solution python3 test_lab.py` for every
  `labs/<dir>/test_lab.py` on Python 3.11 with no model backend, plus this kit's suite.
- `prompted_tools()` (tool calling on backends without native tools) is planned, not built. Build
  it once, in `labkit/adapters.py`, with the first of labs 2.3 and 2.6.

## Developing labkit

```bash
python3 -m unittest discover labs/_kit/labkit/tests          # offline suite
black labs/_kit/labkit && isort --profile black labs/_kit/labkit
flake8 --max-line-length 88 --extend-ignore E203 labs/_kit/labkit
mypy labs/_kit/labkit --ignore-missing-imports
pylint --rcfile labs/_kit/.pylintrc labs/_kit/labkit
bandit -r labs/_kit/labkit -x labs/_kit/labkit/tests
```

## Verified on

| Check | What it shows | Result |
|---|---|---|
| K-V1 offline suite | 66 unit tests, no network (5 of them drive the real `openai` 2.30.0 SDK against a fake server on 127.0.0.1) | **Passed** 2026-12-07, macOS, Python 3.12.9 |
| K-V2 Colab plain | `connect()` picks `colab_ai`; `generate`, `stream`, `generate_json` (5 tries, ≥ 4 valid), `report()` | **Pending**: needs a fresh free Colab runtime. Record `pip show openai` there and update the pin. |
| K-V3 Colab process boundary | `%run test_lab.py --live` reaches `colab_ai`; whether `!python3 test_lab.py --live` does too | **Pending** (Colab) |
| K-V4 `colab_ai_ext` probe | system role, temperature, `n>1`, JSON mode, tools through the proxy | **Pending** (Colab). Backend stays off until it passes. |
| K-V5 local | picks `ollama` with a pulled model; picks `gemini` with only `GEMINI_API_KEY` | **Pending**: selection logic is unit-tested with patched detection; not yet run against a live Ollama server or Gemini key |
| K-V6 no backend | `connect()` raises `NoBackend` with fixes; `required=False` and `live_llm()` return `None` with SKIP | **Passed** (unit tests, detection patched) |
| K-V7 budget | call 2×budget+1 raises `BudgetExceeded`; one warning past the budget | **Passed** (unit tests) |
| K-V8 secrets | no key value in `doctor()`, `report()`, `connect()` output, or exception texts | **Passed** (unit tests with fake keys) |

Not yet confirmed against live provider catalogs: the default models `gpt-5-mini` (openai),
`claude-haiku-5-5` (anthropic), and the `gemini-2.5-flash` fallback. The NVIDIA default
`nvidia/nemotron-3.5-lightning-30b-a3b` was chosen on 2026-12-07 from the public catalog listing
(`GET https://integrate.api.nvidia.com/v1/models`, 32 models), but no call was made with a key.

`google.colab.ai` is a public preview; its default model, quotas, and API may change. Re-run K-V2
before each lab release.
