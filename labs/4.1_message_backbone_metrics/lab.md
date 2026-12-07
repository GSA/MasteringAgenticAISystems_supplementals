---
title: "Build a Lossless Message Backbone for a Document-Intake Agent Fleet and Read Its Latency Histogram"
chapter: "4.1"
knowledge_items:
  - "4.1: RabbitMQ topic-exchange routing by routing key (* matches one word, # matches zero or more) and silently dropped unroutable messages"
  - "4.1: guaranteed delivery through acknowledgments: redelivery of unacknowledged messages after a consumer crash, a delivery limit, and a dead-letter queue for poison messages"
  - "4.1: Kafka distributed log with consumer-managed offsets: independent consumer groups, commit versus position, replay from an offset, and retention limits"
  - "4.1: Prometheus metric types (counter, gauge, histogram) and percentile estimation from cumulative histogram buckets for LLM latency, plus token and cost-per-interaction counters"
  - "4.1: alerting on sustained threshold violations (a for-duration) rather than transient spikes"
prerequisites:
  - "Chapter 4.1 read first (Chapter 1.3 on multi-agent coordination helps but is not required)"
  - "Comfortable reading Python classes, dicts, lists, and deques"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed for any graded part"
learning_objectives:
  - "Implement at-least-once delivery for an agent work queue: ack, reject with requeue, redelivery after a consumer crash, and dead-lettering past a delivery limit, with no message lost"
  - "Implement Kafka-style consumer-group offsets (poll, commit, seek) and use them to replay a day's events through a new prompt release without disturbing the live consumer"
  - "Estimate p50, p95, and p99 latency from cumulative histogram buckets the way Prometheus does, and explain where the estimate departs from the raw values"
  - "Choose RabbitMQ-style or Kafka-style messaging for a workload, and decide when an alert should page, from the printed backbone dashboard"
estimated_lab_time: "45-60 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 4.1: Message Backbone and Latency Histogram

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/4.1_message_backbone_metrics/lab.ipynb)

> **Synthetic data only.** Every document, office, vendor, price, and latency in
> this lab is made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Make an agent work queue lose nothing: acknowledge finished work, retry
   failed work, redeliver what a crashed agent was holding, and park a message
   that keeps failing.
2. Track consumer-group offsets on an event log (poll, commit, seek), and replay
   a day of documents through a new prompt release without disturbing the live
   consumer.
3. Estimate p50, p95, and p99 latency from histogram buckets the way Prometheus
   does, and say where the estimate departs from the real values.
4. Choose a work queue or an event log for a workload, and decide when an alert
   should page a person.

## Scenario

You run the platform for *IntakeHub*, the document intake of a fictional state
records office. An ingestion agent publishes every scanned invoice, contract,
and receipt. Specialist extraction agents work their own queues, and analytics
keeps an event log of everything that arrived. Last month a contract agent
crashed mid-batch and two filings were never processed. This month the team
ships a new extraction prompt and wants yesterday's documents re-run through it.
Make the backbone lose nothing, make replay possible, and give leadership a
latency dashboard that pages only when it should.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and connects to Colab's built-in model if one is available. No
graded cell needs a model. `labkit.doctor()` should report `colab_ai`, which
only the optional live section uses. The Colab machine is temporary, so download
your `starter.py` before you leave.

**Locally:** you need Python 3.10+ and nothing else.

```bash
cd labs/4.1_message_backbone_metrics
pip install -r requirements.txt   # installs nothing: standard library only
python3 starter.py                # the We Do output, then the unfinished TODOs
python3 test_lab.py               # run the self-check now, before changing anything
```

For the optional live test on your own machine, also run
`pip install -r ../_kit/requirements.txt` and set up one model backend (see
`labs/_kit/README.md`).

| File | What it holds |
|---|---|
| `starter.py` | The only file you edit: `WorkQueue`, `EventLog`, `histogram_quantile` |
| `backbone.py` | Provided: messages, the topic exchange, metrics, the alert rule |
| `intake_data.py` | Provided: one synthetic day of 24 documents and its rules |
| `intake_runner.py` | Provided: the simulated agents, the dashboard, the replay demo |

Nothing here starts a broker or a Prometheus server. Queues and logs are Python
objects, and the latencies are injected by rule, so every run prints the same
numbers.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`).

**Step 1: route documents.** Run `show_routing()`. It prints four queue bindings
and where seven sample keys go. `doc.invoice.urgent` lands in two queues,
`doc.contract` matches `doc.contract.#` (`#` can be zero words), and
`doc.permit.routine` is `UNROUTABLE`. *Why this matters:* a topic exchange copies
a message to every queue that matches. A message that matches none is dropped,
unless the publisher marks it `mandatory` or the exchange has an alternate
exchange, and no queue counter ever shows it.

**Step 2: read the metrics.** Run `demo_metrics()`. It prints, in the Prometheus
text format, two counters, a gauge, and a histogram of five latencies, then the
success ratio of the two counters. *Why this matters:* a counter only rises, so
you read it as a rate or a ratio. A gauge moves both ways and keeps only the
latest value. Histogram buckets are cumulative (each counts everything at or
below its `le`), which lets you estimate percentiles later and add the buckets
of many replicas together.

**Step 3: decide when to page.** Run `show_alerts()`. It evaluates "p95 above
3.0 s" on a ten-minute series twice: with no for-duration and with `for: 2m`.
*Why this matters:* without a for-duration the one-minute 4.9 s spike pages
someone. With `for: 2m` the spike stays `pending` and only the sustained run
fires.

**Checkpoint:** `python3 test_lab.py` shows the three `TestGuided` tests passing,
18 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the three TODOs in `starter.py`. Do not rename anything:
`test_lab.py` and `intake_runner.py` call these names directly.

**TODO 1: `WorkQueue.get`, `ack`, `reject`, `crash`.** `put`, `stats`, and
`conserved` are provided. Waiting messages are in the deque `ready`, messages out
with a consumer are in `unacked` (delivery tag to `Delivery`), parked messages
are `(message, reason)` pairs in `dead_letters`, and `counts` holds the totals.

- `get(consumer)` returns `None` if nothing is waiting. Otherwise take the front
  message and add 1 to its `acquired_count`. Give the delivery the next tag (tags
  start at 1), set `redelivered` when `acquired_count > 1`, store the `Delivery`
  in `unacked`, and count `deliveries` (and `redelivered` when it is true).
  Return the `Delivery`.
- `ack(tag)` removes the delivery and counts `acked`. An unknown or repeated tag
  raises `DeliveryError(f"unknown delivery tag {tag}")`.
- `reject(tag, requeue=True)` raises `DeliveryError` for an unknown tag. With
  `requeue=False`, dead-letter the message with reason `"rejected"`. Otherwise add
  1 to its `delivery_count`. If the count is now above `delivery_limit`,
  dead-letter it with reason `"delivery_limit"`; if not, put it back at the
  **front** of `ready`.
- `crash(consumer)` takes back that consumer's deliveries in ascending tag order
  and adds 1 to each message's `delivery_count`. Dead-letter any message above the
  limit. Return the rest to the front **in their original order**. Return the
  number of deliveries affected (0 if none).

Dead-lettering appends `(message, reason)` and counts `dead_lettered`.
`conserved()` (enqueued = acked + dead-lettered + waiting + out) must always hold.

**TODO 2: `EventLog.poll`, `commit`, `seek`.** `append`, `end_offset`,
`log_start`, `committed`, `restart`, `lag`, and `apply_retention` are provided.
Keep each group's next offset in `_position` and its committed offset in
`_committed`. `_records[0]` is the event at offset `log_start`.

- `poll(group, max_records=10, auto_offset_reset="earliest")` returns a list of
  `(offset, event)` pairs. Raise `ValueError` if `max_records < 1` or the reset
  value is not `"earliest"` or `"latest"`. A new group's position and committed
  offset both start at `log_start` (earliest) or `end_offset` (latest). Raise
  `OffsetOutOfRange` if the position is below `log_start`. Return up to
  `max_records` records from the position and advance the position. Never touch
  the committed offset.
- `commit(group)` sets the committed offset to the position and returns it. An
  unknown group raises `KeyError`.
- `seek(group, offset)` raises `OffsetOutOfRange` unless
  `log_start <= offset <= end_offset`. An unknown group starts as an earliest
  group. Set the position; leave the committed offset alone.

**TODO 3: `histogram_quantile(q, buckets)`.** `buckets` is a list of
`(le, cumulative_count)` pairs ending with `math.inf`.

- Raise `ValueError` for any of: `q` outside (0, 1]; fewer than two buckets; a
  last `le` that is not infinity; a first `le` of 0 or less; `le` values that do
  not strictly increase; counts that are negative or that decrease.
- A total of 0 returns `None`.
- Let `rank = q * total` and take the first bucket whose count is at least `rank`.
  If that is the infinity bucket, return the highest finite `le`.
- Otherwise return `lower + (le - lower) * (rank - prev) / (count - prev)`, where
  `lower` is the previous bucket's `le` (0 for the first bucket) and `prev` is the
  previous bucket's count.

Then run `print_dashboard(run_intake_day())` and `replay_demo()` (both provided).
In the notebook, you can also put a real model behind your queues with
`run_live_sample(llm)`: six synthetic documents, typically 6 model calls and
never more than 18. A reply that is not valid JSON, or has the wrong document
type or amount, is rejected, so your redelivery and delivery limit act on real
model failures.

**Where this lab simplifies the real systems.**

- *RabbitMQ.* The delivery limit is a quorum-queue feature (classic queues have
  none). Since RabbitMQ 4.3, `basic.reject` and a lost consumer count toward it,
  but a `basic.nack` requeue does not. A message over the limit is dead-lettered
  only if a dead-letter exchange is configured; otherwise it is dropped. The lab
  always keeps it. RabbitMQ also decides where a requeued message goes (a classic
  queue aims for its original position); the lab always uses the front.
- *The limit of 2* is small so you can watch it act. The quorum-queue default is
  20: with `run_intake_day(delivery_limit=20)`, D07 is delivered 21 times before
  it is parked.
- *Kafka.* The lab's log has one partition. When a position is no longer
  retained, a real client applies `auto.offset.reset`; the lab raises
  `OffsetOutOfRange` so you notice. Real retention is by age or size, not
  "keep the last 12".
- *Prometheus.* `histogram_quantile` normally runs on the `rate()` of bucket
  counters over a time window. It also accepts `q = 0` and answers `NaN` for an
  empty histogram, where the lab raises or returns `None`.

### Hint Ladder

**Hint 1 (Gentle):** Every message is waiting, out with a consumer, done, or
parked. If those four counts ever stop adding up to what arrived, something was
lost. For the log, ask: is "read" the same as "finished"?

**Hint 2 (Moderate):**

- TODO 1: use the `deque`'s `popleft` and `appendleft`. Requeue in reverse so the
  order survives.
- TODO 2: keep two dicts, `_position` and `_committed`. A record's index is
  `offset - log_start`.
- TODO 3: this is Prometheus linear interpolation. With buckets
  `[(1, 2), (2, 6), (inf, 8)]`, p50 has rank 4 and falls in (1, 2], so the answer
  is `1 + (4 - 2) / (6 - 2) = 1.5`.

**Hint 3 (Strong):**

- TODO 1: for a crash,
  `held = sorted(t for t, d in self.unacked.items() if d.consumer == consumer)`,
  and at the end `for m in reversed(survivors): self.ready.appendleft(m)`.
- TODO 2:
  `batch = self._records[pos - self.log_start : pos - self.log_start + max_records]`.
- TODO 3: because `q > 0`, `rank > 0`, so the chosen bucket always has
  `count > prev` and you never divide by zero.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] The run ends with `Ran 23 tests` and `OK (skipped=2)`: all 21 Layer 1 tests
      print `ok` (3 guided, 7 for TODO 1, 6 for TODO 2, 5 for TODO 3), with no
      edits to `test_lab.py`.
- [ ] The dashboard shows `CONSERVED: PASS` four times, `UNROUTABLE: D24`,
      `DEAD-LETTERED: D07 (delivery_limit)`, and the line
      `p50/p95/p99 (histogram): 1.167 / 1.992 / 8.000 (at least; +Inf bucket)`.
- [ ] `replay_demo()` shows 34 live deliveries of which 10 are duplicates,
      committed offset 24 with lag 0, 24 events reprocessed by v3, log start 12
      after retention, `True` for the seek below retention, and 12 audit events.

Optional and ungraded: `python3 test_lab.py --live` (in Colab,
`%run test_lab.py --live`) sends four documents to a real model, at most 12
calls. It passes when none is lost, at least three are extracted correctly, and
your estimates fall in the same bucket as the real percentiles. Without a model
backend the two tests are skipped. A backend that fails makes the run fail.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell near the end
runs the reference solution's dashboard and replay. Read them and answer:

1. Was any document lost?
2. Which backbone lets analytics re-run yesterday's documents through prompt v3,
   and what limits it?
3. Mean latency is 1.59 s against a 3.0 s budget. Is that fine? Should the 4.9 s
   spike page someone?

<details>
<summary>Answers</summary>

1. No queued one: 27 queued copies of the documents = 26 acked + 1 dead-lettered
   (D07, a blank scan, kept for a person to review). But D24, a permit
   application, matched no binding. It never reached a queue and shows only on the
   `UNROUTABLE` line. Add an alternate exchange so such documents are kept.
2. The event log: `reprocessed_v3` is 24 while the live consumer stayed at lag 0.
   The queues deleted each message when it was acked. Retention limits the log:
   after keeping the last 12 events, a seek to offset 0 fails.
3. The mean hides a 9.0 s outlier (the histogram can only say p99 is "at least
   8 s"). Do not page on the spike: with `for: 2m` the only page is at minute 7.
   Without a for-duration there are 2 pages, 1 of them false.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the tables your run printed: "Here is a dashboard from a
document-intake agent backbone. As my operations advisor, which workloads belong
on a work queue and which on an event log, and what single latency alert rule
would you set?"

## Independent challenge (optional, no solution provided)

1. **Gateway.** Put a gateway in front of the exchange that runs in the order the
   chapter gives for Kong plugins: API-key check, per-consumer token bucket,
   routing. Send 100 requests and count the `401` and `429` answers.
2. **Partitions.** Split the log into 3 partitions keyed by
   `zlib.crc32(doc_id.encode()) % 3`, read by two consumers in one group. Show
   that order holds per key but not across the whole log.
3. **Idempotent consumer.** Make live-extract skip a `doc_id` it has already
   processed, and show that the 10 duplicates cost nothing.
4. **Release labels.** Give the metrics a release-fingerprint label and compare
   v2 and v3 on the replayed events. Check first that both series exist. (Chapter
   4.2 builds canary rollout on this.)

## Key Points

- Acknowledge after the work, redeliver what a crashed consumer held, and cap
  redelivery so a poison message cannot loop forever.
- Unroutable messages never reach a queue, so watch them separately.
- A log separates "read" from "committed". A restart re-reads uncommitted work,
  so consumers must tolerate duplicates. Replay is a seek, bounded by retention.
- Histogram percentiles are estimates bounded by bucket edges, and the mean hides
  the tail.
- A for-duration turns a spike into `pending`, not a page.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| At-least-once work queue | 4.1: topic-exchange routing; 4.1: guaranteed delivery through acknowledgments | We Do, Step 1; You Do, TODO 1 | `test_lab.py::TestGuided.test_topic_routing_table`; `TestTodo1WorkQueue` (all 7) |
| Offsets and replay | 4.1: Kafka distributed log with consumer-managed offsets | You Do, TODO 2; `replay_demo()` | `test_lab.py::TestTodo2EventLog` (all 6) |
| Histogram percentiles | 4.1: Prometheus metric types and percentile estimation | We Do, Step 2; You Do, TODO 3 | `test_lab.py::TestGuided.test_metrics_exposition_format`; `TestTodo3HistogramQuantile` (all 5) |
| Choose a backbone; decide when to page | 4.1: Kafka distributed log; 4.1: alerting on sustained violations | We Do, Step 3; the dashboard; Analyst path | `test_lab.py::TestGuided.test_alert_states_sustained_vs_transient`; Analyst answers match the printed numbers |

## Further reading

- RabbitMQ, "Consumer Acknowledgements and Publisher Confirms",
  <https://www.rabbitmq.com/docs/confirms>.
- RabbitMQ, "Quorum Queues" (see Poison Message Handling),
  <https://www.rabbitmq.com/docs/quorum-queues>.
- RabbitMQ tutorial, "Topics",
  <https://www.rabbitmq.com/tutorials/tutorial-five-python>.
- Apache Kafka, "Design" (see Consumer Position),
  <https://kafka.apache.org/44/design/design/>, and "Consumer Configs" (see
  `auto.offset.reset`),
  <https://kafka.apache.org/44/configuration/consumer-configs/>.
- Prometheus, "Metric types",
  <https://prometheus.io/docs/concepts/metric_types/>.
- Prometheus, "Query functions" (`histogram_quantile`),
  <https://prometheus.io/docs/prometheus/latest/querying/functions/#histogram_quantile>.
- Prometheus, "Alerting rules",
  <https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/>.
