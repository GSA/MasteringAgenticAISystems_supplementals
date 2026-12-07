---
title: "Build a Streaming Answer Reader That Measures Time to First Token and Catches Broken Streams"
chapter: "2.9"
knowledge_items:
  - "2.9: perceived versus actual latency: time to first token (TTFT) versus total response time, and why a batch response shows nothing until it is done"
  - "2.9: Server-Sent Events framing (data:, event:, id: fields; blank-line event boundaries; text/event-stream) and incremental parsing of network chunks that split events, lines, or UTF-8 characters"
  - "2.9: streaming robustness: mid-stream error events, client disconnection, and user cancellation that closes the upstream generator (no zombie streams)"
  - "2.9: TTFT instrumentation: start the clock at request time, count only non-empty content, and separate intermediate status events and retrieval time from model time"
prerequisites:
  - "Chapter 2.9 read first (helpful, not required; the lab restates what it needs)"
  - "Comfortable reading Python functions, loops, and the difference between bytes and str"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; a model backend is optional because the graded core runs offline"
learning_objectives:
  - "Parse a Server-Sent Events byte stream incrementally so that events, lines, and UTF-8 characters split across network chunks come out exactly as sent"
  - "Measure first feedback, time to first token, and total time with an injectable clock, counting only non-empty content"
  - "Classify how a stream ended (complete, error, disconnected, cancelled) and close the upstream source when you stop early"
  - "Compare batch and streaming delivery of the same answer on a live model and explain perceived versus actual latency from the measured numbers"
estimated_lab_time: "35-45 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 2.9: Streaming Answer Reader

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/2.9_sse_stream_reader/lab.ipynb)

> **Synthetic data only.** Lumen City Transit, its riders, and its refund rules
> are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Read a Server-Sent Events (SSE) stream that the network cuts into pieces
   anywhere, even in the middle of a letter, and get every event exactly as sent.
2. Measure what a user feels: when the first sign of life appeared, when the
   first words appeared (time to first token, TTFT), and when it all finished.
3. Say how each stream ended (complete, error, disconnected, or cancelled) and
   close the source when you stop early.
4. Compare batch and streaming delivery of the same answer on a live model and
   explain perceived versus actual latency with your own numbers.

## Scenario

You are on the digital services team at Lumen City Transit, a fictional transit
authority. Riders ask its help assistant about fare refunds, stare at an empty
chat bubble for six to nine seconds, tap Retry, and double the load. A streaming
pilot fixed the wait but broke trust: some answers show garbled text like
"L�nea Verde", and others stop halfway with no error. Build the stream reader
the web and mobile teams will port: one that survives any network split, measures
what riders actually feel, and says honestly how every stream ended.

There is no web server in this lab. A provided chain of Python generators in
`stream_env.py` carries the same bytes a web framework's streaming response would:

```text
serve_sse (server) -> rechunk (network) -> client_events (your parser) -> your consume
```

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. With no backend, every graded cell still runs. The Colab machine is
temporary, so download your `starter.py` when you finish.

**Locally:** you need Python 3.10+. A model backend (see `labs/_kit/README.md`)
is needed only for the live cells and Layer 2.

```bash
cd labs/2.9_sse_stream_reader
pip install -r requirements.txt
python3 starter.py     # replays the recorded streams, or says which TODOs are left
python3 test_lab.py    # run the self-check now, before changing anything
```

To run the model cells locally, start Python in the lab folder:

```python
import starter, stream_env
import labkit  # found because importing starter adds labs/_kit to the path
llm = labkit.connect(needs={"text", "stream"}, call_budget=30, required=False)
```

## We Do (Guided)

**Step 1: look at the wire.** Run `stream_env.show_wire("clean")`. It prints the
11 pieces (segments) a client receives, with arrival time, size and raw bytes,
and marks segments 6 to 8 `(splits a character)`. How many events do you count,
and when could the first word of the answer appear? *Why this matters:* a blank
line, not a network chunk, ends an event. The first bytes arrive at 0.05 s, but
they are a `: connected` comment, not an answer.

<details>
<summary>Check your count</summary>

Eight events and one comment. The first word can appear at 1.45 s, when the blank
line that completes its event arrives. Segment 6 (1.30 s) already holds
"Refunds for L" and half of the letter "í", but its event is not finished, so
there is nothing to show yet.

</details>

**Step 2: learn the framing rules.** Run `stream_env.demo_framing()`. It parses
small wires with the provided `parse_complete`: one space after the colon is
removed (`data:  delays` gives `" delays"`, keeping the second space), several
`data:` lines make one event, and a line starting with `:` is a comment. The last
two cases frame a two-paragraph answer with the shortcut
`f"data: {text}\n\n"` and then with `encode_event`. *Why this matters:* the
shortcut loses the second paragraph, because a line without `data:` is ignored.
Every line of the text needs its own prefix.

**Step 3: perceived versus actual, live.** Run
`starter.compare_batch_stream(llm)` (2 model calls). It prints, for the same
question: mode, first text visible, complete, and number of chunks. *Why this
matters:* in batch mode the first text appears exactly when the answer is
complete, so the user waits the whole time with nothing to read. Without a model,
this prints a made-up table labeled `EXAMPLE`.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
16 tests reported as `ERROR` with `NotImplementedError: TODO n`, and four
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the two parts marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

**TODO 1, `SSEParser.feed(self, chunk: bytes) -> list[Event]`.** You may add
state in `__init__`. The provided `self._interp = LineInterpreter()` applies the
field rules to one complete line: `self._interp.line(text)` returns an `Event` or
`None`. You handle everything incremental:

- decode UTF-8 across chunk boundaries: a split character comes out whole, never
  as the replacement character and never as an exception;
- a line ends at `\r\n`, `\n`, or a lone `\r`, and a `\r\n` split across two
  chunks is still one ending;
- pass each complete line, without its ending, to `self._interp.line`, and return
  the events it dispatches, in order, or `[]`;
- hold partial lines for the next call; a stream that ends in the middle of an
  event never yields that event;
- raise `TypeError("feed() expects bytes")` for anything that is not `bytes` or
  `bytearray`.

A browser's parser also removes a byte order mark at the very start of a stream.
This lab leaves that out.

**TODO 2,
`consume(events, *, clock=time.perf_counter, t0=None, stop_after_s=None) -> StreamResult`.**
`StreamResult` is provided, with the fields `text`, `outcome`, `ttft_s`,
`first_feedback_s`, `total_s`, `n_tokens`, `statuses`, `error` and
`last_event_id`.

- Raise `ValueError` if `stop_after_s` is below 0. If `t0` is `None`, set
  `t0 = clock()`. All times are `clock() - t0`; read the clock once per event.
- For each event, in this order:
  1. if `stop_after_s` is set and the time is at or past it, the outcome is
     `"cancelled"`: stop without handling this event;
  2. record `last_event_id = event.id`;
  3. a `status` event: append its data to `statuses`; it counts as first feedback;
  4. an `error` event: set `error` to its data, outcome `"error"`, stop;
  5. a `message` equal to `[DONE]`: outcome `"complete"`, stop;
  6. an empty `message`: skip it (not a token, not feedback);
  7. any other `message`: add it to `text`, count one token, and set `ttft_s` and
     `first_feedback_s` if they are not set yet;
  8. any other event type: ignore it.
- If the events run out and none of the above decided the outcome, it is
  `"disconnected"`.
- Always call `events.close()` in a `finally` block, if `events` has it. Set
  `total_s` after the loop.

**Then try it.** Run `starter.replay_table()`. With a backend, run
`starter.run_pipeline(llm)` and then
`starter.run_pipeline(llm, stop_after_s=0.85)`, printing each with
`starter.print_result(result, stats)`. Your reader checks the stop time only when
an event arrives, so a cancelled run returns when the next event does, which can
be well after 0.85 s.

### Hint Ladder

**Hint 1 (Gentle):** A chunk is not an event, a line, or even a character. What
must your parser remember between two `feed()` calls so nothing is lost or
emitted early? For the consumer: when did the rider see the first word, measured
from when?

**Hint 2 (Moderate):**
- TODO 1: you need `codecs.getincrementaldecoder("utf-8")()`, a string buffer for
  the current line, and a "last character was `\r`" flag.
- TODO 2: one `for` loop that reads `clock()` once per event. Four things decide
  the outcome: `[DONE]`, an `error` event, your stop time, or the loop ending.
  Put `close()` in `finally`.

**Hint 3 (Strong):** TODO 1, with `self._dec`, `self._line` and `self._after_cr`
created in `__init__`:

```text
for ch in self._dec.decode(chunk):
    if self._after_cr:
        self._after_cr = False
        if ch == "\n": continue          # second half of a CRLF
    if ch in "\r\n":
        self._after_cr = ch == "\r"
        ev = self._interp.line(self._line); self._line = ""
        if ev: keep ev
    else:
        self._line += ch
```

TODO 2:

```text
try:
    for ev in events:
        now = clock() - t0
        ... the eight rules in order, using break for the three that stop ...
finally:
    getattr(events, "close", lambda: None)()
```

An empty message `""` is not a token.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 24 tests` and `OK (skipped=4)`: all
      20 Layer 1 tests print `ok` (4 guided, 6 for TODO 1, 10 for TODO 2), with
      no edits to `test_lab.py`.
- [ ] `starter.replay_table()` prints these rows (times in seconds):

  | stream | outcome | first byte | first feedback | TTFT | total | tokens | last id |
  |---|---|---|---|---|---|---|---|
  | clean | COMPLETE | 0.05 | 0.30 | 1.45 | 2.55 | 3 | 3 |
  | clean_crlf | COMPLETE | 0.05 | 0.30 | 1.45 | 2.55 | 3 | 3 |
  | error_midstream | ERROR | 0.30 | 0.30 | 1.10 | 1.70 | 1 | 1 |
  | truncated | DISCONNECTED | 0.40 | 0.40 | 0.40 | 3.80 | 2 | 2 |

- [ ] With `--live`, the four `TestLive` tests pass (at most 12 model calls).
      This counts whenever a model backend exists, which is always the case in
      Colab. Outside Colab with no backend, `SKIP` counts as done.
- [ ] `labkit.report()` shows 30 calls or fewer, adding up all its lines.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and
`test_todo2_*` checks TODO 2 (the `pipeline` ones need both).

The live checks depend on the model delivering its answer in several pieces. If
`test_live_ttft_before_total` reports `chunks=1` or `chunks=2`, your backend
held the text back and sent it in large blocks (buffering). That check, and
possibly the batch comparison, can then fail even though your code is right;
Layer 1 is the test of your code.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst cell runs the
reference solution's `report(llm)`, which prints the replayed streams (with the
text each rider saw), batch versus stream, one live run, and one cancelled run.
Use Colab for this: without a model, the live rows are skipped and the batch
table is only a made-up example. Then answer:

1. How long did a rider look at an empty bubble in batch mode, and in streaming
   mode?
2. In the live pipeline row, what share of TTFT was the 0.80 s simulated search?
   What would you fix first?
3. Which recorded stream would a screen that only watches for "connection closed"
   show as finished?

<details>
<summary>Answers</summary>

1. Batch: the first text appears only when the whole answer is complete. Stream:
   text appears at its TTFT, much sooner, while the total time stays similar.
   (The batch-versus-stream table times the model alone; the live pipeline row
   adds the 0.80 s search.)
2. The share is 0.80 divided by TTFT, and the report prints it. Above 50%,
   retrieval is the first thing to fix (the chapter puts it at 50 to 70% of TTFT
   in retrieval-based assistants). The status events gave the rider feedback at
   about 0.00 s, while the search was still running.
3. `truncated`: it ends DISCONNECTED at 3.80 s and the text stops at "delays
   take". Only `[DONE]` shows that an answer is whole.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the two tables your run printed: "Here are latency numbers
for the same assistant answer delivered as a batch and as a stream. As my
advisor, which number should our service dashboard track, and what target would
you set for a help-desk assistant that searches documents first?"

## Independent challenge (optional, no solution provided)

1. **Resume after a drop.** Reconnect with `Last-Event-ID` set to
   `result.last_event_id` and show that no token is repeated.
2. **Go async.** Port `consume` to `async for`, closing with `aclose()`, so a
   Stop button works even while no event is arriving.
3. **Interrupt mid-answer.** Simulate the chapter's mid-stream correction with two
   queues, one in each direction. This is the case WebSockets are for.
4. **Cache repeated questions** before `serve_sse` and measure how far TTFT drops.

## Key Points

- Users feel the time to first token, not the total time. A batch answer's first
  text arrives at its total time.
- Network chunks split events, lines, and characters anywhere. Keep the decoder,
  the current line, and the current event from one chunk to the next.
- Each line of data needs its own `data:` prefix, one leading space is removed,
  and a blank line ends the event.
- Start the clock when the request is sent, count only non-empty content, and
  send status events while you search.
- Only `[DONE]`, this stream's end marker, means complete. Silence means
  disconnected. An `error` event keeps the partial text and shows the user a
  plain message, not the exception.
- Stopping your loop is not cancelling until you `close()` the source (async:
  `aclose()`), and each layer must pass the close on. Here the close reaches the
  server's generator. It does not prove the model request stopped. `labkit`
  closes its OpenAI-style connection when you close the stream, but other clients
  may hold theirs open until Python cleans up. In production, close the
  provider's stream object yourself.
- SSE fits one-way answers. WebSockets suit input from the user while the answer
  is still arriving.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Parse SSE bytes incrementally | 2.9: Server-Sent Events framing and incremental parsing | We Do, Steps 1 and 2; You Do, TODO 1 | `test_lab.py::TestTodo1Parser` (all 6); `TestTodo2Pipeline.test_todo2_pipeline_r2_crlf_equals_r1` |
| Measure first feedback, TTFT, total | 2.9: TTFT instrumentation | You Do, TODO 2 | `test_todo2_consume_complete`, `test_todo2_t0_respected`, `test_todo2_pipeline_r1_clean`; `TestLive.test_live_ttft_before_total` |
| Classify endings and close the source | 2.9: streaming robustness | You Do, TODO 2; the cancelled run | `test_todo2_error_midstream`, `test_todo2_disconnect`, `test_todo2_cancel`, `test_todo2_pipeline_faults`; `TestLive.test_live_cancel_closes_upstream` |
| Compare batch and streaming delivery | 2.9: perceived versus actual latency | We Do, Step 3; Analyst path | `TestLive.test_live_stream_beats_batch_on_first_text`; the `replay_table()` rows |

## Further reading

- WHATWG HTML Standard, §9.2 "Server-sent events",
  <https://html.spec.whatwg.org/multipage/server-sent-events.html>. The parsing
  rules this lab follows, and `Last-Event-ID`.
- MDN, "Using server-sent events",
  <https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events>.
- Python documentation,
  [`codecs.getincrementaldecoder`](https://docs.python.org/3/library/codecs.html#codecs.getincrementaldecoder)
  and
  [`generator.close()`](https://docs.python.org/3/builtins/stdtypes.html#generator.close).
- LangServe README, <https://github.com/langchain-ai/langserve>. It says the
  project the chapter uses has been deprecated since 18 November 2024.
- OpenAI API reference, "Create chat completion",
  <https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create>.
  It documents the `data: [DONE]` message that ends a stream.
