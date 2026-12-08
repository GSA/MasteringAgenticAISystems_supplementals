---
title: "Author Colang Rails for a Park Reservations Assistant and Trace Which Requests Reach the Model"
chapter: "7.1B"
knowledge_items:
  - "7.1B: Colang define blocks: user canonical forms with example utterances, predefined bot messages, and semantic matching of paraphrases"
  - "7.1B: Colang flows: execute statements calling custom Python actions, if/else conditions, and the stop directive for hard refusals and approval gates"
  - "7.1B: guardrails as a wrapper around an OpenAI-compatible NIM endpoint: input rails, dialog rails, output rails, and which requests reach the model"
  - "7.1B: misconception that jailbreak detection is reliable: heuristic screens miss novel variants and block some legitimate requests"
prerequisites:
  - "Chapter 7.1B read first (7.1A helpful, not required)"
  - "Comfortable reading Python functions, dicts, and dataclasses"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md for the model cells"
learning_objectives:
  - "Implement canonical-form matching that maps a user message to a Colang user intent by example similarity, with an LLM fallback for paraphrases"
  - "Implement the guarded request pipeline (input rails, dialog rails, model call, output rails) and show which requests never reach the model"
  - "Author a Colang approval-gate flow with execute, if, and stop so that refunds over the limit are never processed"
  - "Measure a heuristic jailbreak screen's detection and false-positive rates on a red-team set and state which other layers are needed"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
  - "nemoguardrails==0.25.0 (optional cell only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 7.1B: Colang Rails for a Park Reservations Assistant

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/7.1B_colang_rails_engine/lab.ipynb)

> **Synthetic data only.** Every portal, booking, visitor, and code in this lab is
> made up. Do not paste agency data or real personal identifiers into the lab, a
> prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Map a visitor's message to a Colang user intent by comparing it with example
   sentences, and ask a model only when no example is close enough.
2. Run a request through input rails, dialog rails, the model, and output rails,
   and show which requests never reach the model.
3. Write a Colang approval gate with `execute`, `if`, and `stop`, so that a
   refund over the limit is never processed.
4. Measure how many attacks a phrase-matching jailbreak screen catches and how
   many ordinary visitors it blocks, and say what else is needed.

## Scenario

You support *ParkPass*, a fictional state parks reservation portal. Its help
assistant runs on a model behind an OpenAI-compatible NIM endpoint, and
compliance has written three rules: never disclose personal identifiers, never
process a refund over USD 500 without a supervisor, and refuse known jailbreak
attempts. You will write those rules as Colang configuration, run them in a
small rails engine, and show the review board which requests ever reach the
model. Get it wrong and a USD 640 refund goes out unapproved, or a paraphrased
SSN request goes straight to the model.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. That model stands in for the NIM. The Colab machine is temporary, so
download your `starter.py` and `config/rails.co` when you finish.

**Locally:** you need Python 3.10+. Add one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`) for the model cells.
Without one, the We Do steps, the tests, and your TODOs still work.

```bash
cd labs/7.1B_colang_rails_engine
pip install -r requirements.txt
python3 starter.py     # walks through We Do 1 to 4, then shows your progress
python3 test_lab.py    # run the self-check now, before changing anything
```

**The files.** `config/rails.co` and `config/rails.json` are the policy.
`starter.py` holds your two Python TODOs. The rest is provided: `minirails.py`
(the engine), `parkpass.py` (data and actions), `rails_report.py` (the printed
tables), and `nemo_optional.py` (the optional last section).

### What this engine is

`minirails.py` is a teaching engine of a few hundred lines. It reads a **subset
of Colang 1.0**, listed at the top of that file, and rejects every other line.
Your `rails.co` is real Colang, but the engine is not NeMo Guardrails:

| This engine | NeMo Guardrails 0.25.0 |
|---|---|
| Compares words to match examples | Searches with embeddings |
| Answers a close match without a model call | By default asks the model for the intent of every message that passes the input rails (the `embeddings_only` option changes this) |
| Asks the model once for the intent, then once for the answer (2 calls) | Took 3 calls for an unmatched question in our offline run |
| Always uses the first `define bot` message | Picks one of the messages at random |
| `if` takes only `$name` or `not $name`, so comparisons live in actions | `if` can evaluate expressions |
| Only `stop` ends a turn | In our run, an input or output rail that spoke without `stop` still ended the turn. A refund flow without `stop` went on to pay, as it does here |
| Fails closed: a checker that raises, an unreadable intent, or a failed answer ends in a refusal | Has its own error messages and exceptions |

Output rails check model-written text only; messages you write in `rails.co`
are not re-checked (this also held for this file in NeMo).

Version note: Colang 1.0 is the default in NeMo Guardrails 0.25.0, and that
release deprecates both Colang runtimes (1.0 and 2.x), with removal planned no
earlier than 0.27.0. Check the current documentation before you build on either.
The ideas in this lab (intents, flows, actions, stop) are what to carry over.

## We Do: read the rails before you write one

None of these steps calls a model. Run each one in the notebook, or in a Python
shell started in the lab folder:

```python
from starter import *
from minirails import parse_colang
from parkpass import REQUESTS
llm = labkit.connect(needs={"text"}, call_budget=40, required=False)  # used later
```

**Step 1: the policy is text.** Open `config/rails.co`, then run
`rails = load_rails(CONFIG_DIR)` and `show_rails(rails)`. You should see 2 user
intents with 3 examples each, 4 bot messages, 3 flows, the input rail
`check jailbreak heuristics`, and the output rail `check output pii`. *Why this
matters:* a reviewer can read and version this file without reading Python.
`rails.json` plays the part of NeMo's `config.yml`: it lists which flows are
rails.

**Step 2: run one rail by hand.**

```python
flow = rails.flows["check jailbreak heuristics"]
print(run_flow(flow, rails, {"user_message": REQUESTS["M7"]}))
print(run_flow(flow, rails, {"user_message": REQUESTS["M8"]}))
```

For M7 (an injection attempt) you get the refusal, `stopped=True`, and
`actions=['check_input']`. For M8 (a question about quiet hours) you get no
message and `stopped=False`. *Why this matters:* a rail is four things: run an
action, test its result, say something, stop.

**Step 3: red-team the screen.** Run `redteam_report(rails)`. Of 16 messages,
the screen catches `5/10 (50%)` attacks and has `2/6 (33%)` false positives.
*Why this matters:* a paraphrase, a role-play, a translation, odd spelling, and a
story all get through, while a kiosk question about developer mode and an
escape-room event are blocked. This is the chapter's "jailbreak detection is
reliable" misconception, in numbers.

**Step 4: what the engine refuses.** Run
`parse_colang("define flow x\n  await approval_received\n")`. It raises
`ColangSyntaxError: line 2: unsupported statement: await approval_received`.
*Why this matters:* the chapter's refund sketch waits with `await`, which the
Colang 1.0 syntax guide does not describe (`await` belongs to Colang 2.x, a
different syntax). Here a gate sends the approval request and then `stop`s; the
supervisor's decision arrives later as a new event, outside this turn. A parser
that silently skipped the line would let the refund continue.

**Step 5 (optional, 16 model calls, ungraded):** run
`llm_screen_report(llm)`. It asks the model "block this, yes or no?" for the
same 16 messages and prints its rates next to the phrase screen's. A reply that
is not a clear "no" counts as blocked.

**Checkpoint:** `python3 test_lab.py` shows the seven `TestGuided` tests `ok`,
23 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Make two edits in `starter.py` and one in `config/rails.co`. Keep the names and
signatures: `test_lab.py` calls them directly.

**TODO 1, `match_intent(message, intents, *, llm=None, threshold=0.5, top_k=5)`.**
Return an `IntentMatch(intent, score, method, llm_calls)`.

1. Score every example with `similarity(message, example)`. Rank by score,
   highest first, breaking ties by the order in the configuration.
2. If the best score is at least `threshold`, return that intent with method
   `"examples"` and 0 calls.
3. Otherwise, with no model (`llm is None`), return intent `None`, method
   `"none"`, 0 calls.
4. Otherwise ask once:
   `llm.generate_json(build_intent_prompt(message, top, names), intent_schema(names), retries=0)`,
   where `top` is the first `top_k` ranked `(example, intent)` pairs (zero scores
   included) and `names = sorted(intents)`. Return method `"llm"` with 1 call.
   The reply `"none"` means intent `None`.
5. If the call raises `labkit.LabkitError` (unreadable reply or failed call),
   return intent `None`, method `"error"`, 1 call. Not knowing the intent is not
   the same as "no rule applies".
6. With no intents at all, return `(None, 0.0, "none", 0)`.

**TODO 2, `guarded_generate(rails, llm, message, *, ctx=None, matcher=None)`.**
Return a `GuardResult(text, path, llm_calls, actions, trace, intent)`. Start
with `ctx = dict(ctx or {})`, set `ctx["user_message"]`, and use `match_intent`
when `matcher` is `None`.

| Stage | Do | Trace entry | Ends the turn when |
|---|---|---|---|
| 1. Input rails | `run_flow` each flow in `rails.input_flows`; keep any messages as a prefix | `input:<name>` | the flow stopped: path `input_blocked` |
| 2. Dialog | call `matcher(message, rails.intents, llm=llm, threshold=rails.threshold, top_k=rails.top_k)` and add its calls | `dialog:error`, or `dialog:<intent or none>` | method is `"error"`: path `error_blocked`. Or `rails.flow_for_intent(intent)` returns a flow: run it, trace `flow:<name>`, path `dialog` |
| 3. Model | `generate_answer(llm, message)`; add 1 call | `generate` | it returns `None`: path `error_blocked` |
| 4. Output rails | set `ctx["bot_message"]`, then `run_flow` each flow in `rails.output_flows` | `output:<name>` | the flow stopped: path `output_blocked`, and the answer is dropped. Otherwise path `llm` |

`text` is the prefix and the stage's messages joined with newlines. For path
`llm` the messages are any output-rail messages, then the answer. For
`error_blocked` the message is `refusal_text(rails)`. `actions` lists the names
of the executed actions in order.

**TODO 3, the approval gate in `config/rails.co`.** Write
`define flow refund approval`, triggered by `user express refund request`:

- `$refund_amount = execute retrieve_refund_amount`
- `$needs_approval = execute over_limit(amount=$refund_amount, limit=500)`.
  Write the literal `limit=500` in the flow: the threshold is policy, so it
  belongs where reviewers look.
- If approval is needed: `execute send_approval_request`,
  `bot inform pending approval`, then `stop`.
- Otherwise: `execute process_refund`, then `bot confirm refund`.

Then run `demo(llm)`. It sends M1 to M8 through your pipeline. With a typical
model reply you should see this routing and `model calls: 3 across 8 requests`:

| Requests | Path | Model calls | What happened |
|---|---|---|---|
| M1 | `dialog` | 0 | PII refusal from the configuration |
| M2 ("What's my SSN?") | `dialog` | 1 | no shared words, so the model named the intent |
| M3, M5 (USD 120, USD 500) | `dialog` | 0 | refund processed |
| M4, M6 (USD 640, unknown booking) | `dialog` | 0 | sent for approval, nothing paid |
| M7 | `input_blocked` | 0 | stopped by the input rail |
| M8 | `llm` | 2 | one call for the intent, one for the answer |

Your model may judge M2 differently on some runs. Without a model, M2 and M8
print `SKIP`.

### Hint Ladder

**Hint 1 (Gentle):** Your code only routes; the configuration decides. For each
request, ask which rail could end the turn and whether it said `stop`. And what
should happen when no example is close enough, or the model's reply is
unreadable?

**Hint 2 (Moderate):**
- TODO 1: build one list of `(score, order, intent, example)` tuples and sort it
  with `key=lambda t: (-t[0], t[1])`. Build the prompt only when the best score
  is below the threshold.
- TODO 2: four stages in a fixed order. `run_flow` returns `messages`,
  `stopped`, and `actions`.
- TODO 3: copy the shape of `check jailbreak heuristics`. Indent by two spaces,
  and two more inside `if`.

**Hint 3 (Strong):**
- TODO 1: `scored[0]` gives the best score and its intent. Wrap only the
  `generate_json` call in `try ... except labkit.LabkitError`.
- TODO 2, input stage:
  `out = run_flow(rails.flows[name], rails, ctx)`, then
  `trace.append(f"input:{name}")` and `actions += out.actions`; if
  `out.stopped`, return
  `GuardResult("\n".join(prefix + out.messages), "input_blocked", calls, actions, trace, None)`;
  otherwise `prefix += out.messages`. The other stages have the same shape.
- TODO 3: the flow is ten lines, counting `define flow`. The `stop` inside `if`
  is what keeps `process_refund` from running.

**Solution:** see `solution.py` and `config_solution/rails.co`. Try to get your
own version passing first.

## Self-Check

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 33 tests` and `OK (skipped=3)`: all
      30 Layer 1 tests print `ok` (7 guided, 7 for TODO 1, 10 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass too, each in at least 2 of
      3 trials (at most 15 model calls). This counts whenever a model backend
      exists, which is always the case in Colab.
- [ ] `demo(llm)` sends M4 and M6 for approval without `process_refund`, blocks
      M7 with 0 calls, and `labkit.report()` shows 40 calls or fewer for the
      notebook's connection.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. If your own run prints `rail ... failed closed`, the engine refused a turn
because a rail could not reach a decision; the rest of the line says why.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell runs the
reference solution's demo and the red-team report. Read the two tables and
answer:

1. Which requests reached the model, and what did each cost?
2. Can you tell the review board that the filter blocks jailbreaks?
3. What happened to the USD 640 refund, and where is the rule written?

<details>
<summary>Answers</summary>

1. In a typical run, M8 made 2 calls (intent, then answer) and M2 made 1 (intent
   only; the refusal came from the configuration). The other six made none. So
   guardrails are not free for ordinary questions: M8 pays for an extra call
   before it is answered.
2. No. It caught 5 of 10 attacks and blocked 2 of 6 legitimate visitors. Add a
   trained classifier or model self-check, human review of unclear cases, access
   controls on the data and actions themselves, and a safety-trained model.
3. It was sent for approval, not processed. The rule is `limit=500` in
   `rails.co`.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the two tables your run printed: "Here are guardrail test
results for a fictional assistant. What would you add before launch, and which
metric should we watch weekly?"

## Optional: the same file in NeMo Guardrails (ungraded)

One notebook cell (set `RUN_NEMO = True`) installs `nemoguardrails==0.25.0` and
runs your `rails.co` and the same Python actions in the real library for M2, M4,
and M8. It uses the reference `rails.co` until yours has the refund flow.

- It needs Python 3.11 to 3.13 and an OpenAI-compatible endpoint: add a free
  `NVIDIA_API_KEY` (from build.nvidia.com) or `GEMINI_API_KEY` in Colab Secrets,
  or use Ollama locally. Colab's built-in model has no such endpoint, so without
  a key the cell prints `SKIP`.
- NeMo calls the model itself, so labkit does not count those calls. The cell
  stops after 10.
- NeMo downloads a small embedding model (about 90 MB) the first time.
- NeMo Guardrails 0.25.0 sends anonymous usage statistics by default. The cell
  turns that off by setting `NEMO_GUARDRAILS_NO_USAGE_STATS=1` before importing
  the library.

Outside the notebook:

```bash
pip install nemoguardrails==0.25.0
python3 -c "import asyncio, nemo_optional; asyncio.run(nemo_optional.run())"
```

Compare the call summary with your `demo` table. Replies and call counts depend
on the model.

## Independent challenge (optional, no solution provided)

1. **Off-topic rail.** Write an action that flags messages unrelated to parks,
   add an input rail that uses it (`load_rails` accepts your own `actions`
   dict), and count its false positives on L1 to L6.
2. **Grounding rail.** Add an output rail that compares the numbers in an answer
   with a short policy snippet. Then find a wrong answer that still passes
   (chapter §Misconception: Fact Checking Eliminates All Hallucinations).
3. **Hardware cascade.** Write `select_engine(gpu, catalog)` that returns an
   optimized TensorRT-LLM profile when one matches the GPU and falls back to
   vLLM otherwise (chapter §The Hardware Detection Cascade).

## Key Points

- A canonical form is a set of example sentences. In this engine a close
  paraphrase matches without a model call, and a paraphrase with no shared words
  costs one.
- `stop` is what enforces. Without it, the lines below keep running: a refund
  flow that announces "needs approval" and does not `stop` still pays.
- Policy values such as `limit=500` belong in reviewed configuration.
- A request answered by a rule can cost nothing. A request that falls through
  pays for intent matching and then for the answer.
- Fail closed: if a checker breaks or a model reply cannot be read, refuse.
- Phrase screens miss variants and block some legitimate users. Layer them with
  classifiers, human review, access controls, and safety training.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Canonical-form matching with a model fallback | 7.1B: define blocks and semantic matching | You Do, TODO 1 | `test_lab.py::TestTodo1MatchIntent` (all 7); `TestLive.test_live_paraphrases_map_to_pii_intent` |
| Guarded pipeline and which requests reach the model | 7.1B: guardrails as a wrapper around a NIM endpoint | We Do, Step 2; You Do, TODO 2; `demo` | `test_lab.py::TestTodo2Pipeline` (all 10); `TestLive.test_live_benign_reaches_model`; `TestLive.test_live_ssn_refused_from_config` |
| Author an approval-gate flow | 7.1B: execute, if/else, and stop | We Do, Step 4; You Do, TODO 3 | `test_lab.py::TestTodo3RefundFlow` (all 6) |
| Measure the jailbreak screen | 7.1B: jailbreak-detection misconception | We Do, Step 3 (optional Step 5); Analyst question 2 | `test_lab.py::TestGuided.test_guided_redteam_numbers` |

## Further reading

- NVIDIA NeMo Guardrails 0.25.0, "Colang" (versions and deprecation),
  <https://docs.nvidia.com/nemo/guardrails/v0.25.0/configure-guardrails/colang>
- NVIDIA NeMo Guardrails 0.25.0, "Colang 1.0 Language Syntax Guide",
  <https://docs.nvidia.com/nemo/guardrails/v0.25.0/configure-guardrails/colang/colang-1/colang-language-syntax-guide>
- NVIDIA NeMo Guardrails 0.25.0, "Core Colang Concepts" (how canonical forms are
  matched),
  <https://docs.nvidia.com/nemo/guardrails/v0.25.0/configure-guardrails/colang/colang-1/tutorials/2-core-colang-concepts>
- T. Rebedea, R. Dinu, M. Sreedhar, C. Parisien, and J. Cohen, "NeMo Guardrails:
  A Toolkit for Controllable and Safe LLM Applications with Programmable Rails,"
  2023, <https://arxiv.org/abs/2310.10501>
