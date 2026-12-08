---
title: "Score a Voice Agent's Speech Front End: WER, Word Boosting, and Streaming Latency for a Water Utility Service Line"
chapter: "7.5"
knowledge_items:
  - "7.5: ASR accuracy as word error rate (substitutions, deletions, insertions over reference words) under one consistent text normalization, plus a separate error rate on domain terminology"
  - "7.5: Riva word boosting as an additive score bonus during decoding, and its limits: it helps only when the term is already an acoustic candidate, and over-boosting inserts false terms"
  - "7.5: streaming versus offline recognition: provisional interim results versus is_final results, acting early on stable interims, and the accuracy-versus-latency trade-off"
  - "7.5: voice-agent latency budget across ASR, LLM, and TTS stages against conversational turn-taking thresholds"
prerequisites:
  - "Chapter 7.5 read first (the Riva sections matter most; Chapter 2.7 helpful, not required)"
  - "Comfortable reading Python functions, lists, dicts, and nested loops"
  - "A Google account for Colab, or Python 3.10+ locally; no API key or GPU is needed for any graded part"
learning_objectives:
  - "Normalize reference and recognizer transcripts the same way and compute word error rate with substitution, deletion, and insertion counts from an alignment"
  - "Apply word boosting to recorded N-best lists, sweep the boost, and read the effect on WER, missed domain terms, and false term insertions"
  - "Compute each voice turn's response latency under wait-for-final and early-commit policies from recorded streaming events, and classify it against turn-taking thresholds"
  - "Choose a speech configuration for a live voice agent from a scorecard and name the residual error that needs a confirmation step"
estimated_lab_time: "70-80 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 7.5: Voice Turn Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/7.5_voice_turn_scorecard/lab.ipynb)

> **Synthetic data only.** Every call, caller, and system in this lab is made up.
> Do not paste real customer or agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Put what the caller said and what the recognizer wrote into one common form,
   then count the substitutions, deletions, and insertions that make up the word
   error rate (WER).
2. Boost domain words in a recognizer's ranked guesses, and see what that does to
   WER, to missed terms, and to terms that appear when nobody said them.
3. Work out how long a caller waits for the agent's voice, both when the agent
   waits for the final transcript and when it starts early.
4. Pick a speech configuration for a live line, and name the error that still
   needs the agent to read something back to the caller.

## Scenario

You support the voice agent on the *Harbor County Water Utility Service Line*, a
fictional line where residents report water problems. Callers describe what they
see and where, a speech recognizer turns it into text, and an LLM agent fills a
work order for a field crew. Last week the agent logged "backlog prevent her" for
a caller whose landlord had installed a backflow preventer, and callers complain
about the pause before the agent answers. Before the pilot goes county-wide,
measure both problems on six recorded test calls and recommend one
configuration. Get it wrong, and crews arrive with the wrong parts at the wrong
spot while callers hang up.

The six "recordings" are in `voice_data.py`. They were written by hand for this
lab: no audio exists and no speech service was called, so every transcript,
score, and timestamp is synthetic. Their shape follows NVIDIA Riva, the speech
SDK the chapter teaches, in simplified form.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and connects to Colab's built-in model if one is available. Only
one optional step uses a model. The Colab machine is temporary, so download your
`starter.py` when you finish.

**Locally:** Python 3.10+ is enough for everything that is graded.

```bash
cd labs/7.5_voice_turn_scorecard
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

There is nothing to install: `requirements.txt` holds only comments. To try the
optional model step on your own machine, also run
`pip install -r ../_kit/requirements.txt` and set up one backend from
`labs/_kit/README.md`.

| File | What it holds |
|---|---|
| `starter.py` | The four functions you write |
| `voice_reports.py` | Provided helpers, reports, and the optional model step |
| `voice_checks.py` | Provided input checks: bad data raises, it is never skipped |
| `voice_data.py` | The six synthetic calls and the lab's constants |
| `solution.py`, `test_lab.py` | Reference answers and the self-check |

## We Do: what the recognizer actually returns

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, then `from voice_data import *`).

**Step 1: read one call.** Run `show_turn("U2")`. You get what the caller said,
then three ranked guesses (the **N-best list**), each with an acoustic score (how
well it fits the sound) and a language-model score (how likely the words are).
Both are logarithms, so they are negative, and the total closest to zero ranks
first. Below that are the **stream events**: provisional *interim* results with a
`stability` value (the recognizer's guess at whether the text will change), then
one *final* result. *Why this matters:* a recognizer returns ranked, scored
guesses, and shows provisional text before it commits. Your agent decides which
of these to trust. (Real Riva reports one confidence per alternative; the split
into two scores is a teaching device.)

**Step 2: count errors the naive way.** Run `naive_wer_report()`. It splits on
spaces, keeps capitals and punctuation, and finds 9 errors in 54 words (16.7%).
One of the nine is "Mr." against "Mister". The last line shows the same sentence
about the water main, typed the way it was spoken ("fifty feet"), scoring 4
errors in 10 words against "50 ft." *Why this matters:* those are formatting
differences, not recognition errors. WER means nothing until both sides pass
through the same normalization. The one you write in TODO 1 handles capitals,
punctuation, and abbreviations. It deliberately does not turn "fifty" into "50",
so reference and recognizer output must already write numbers the same way.

**Step 3: add up the latency.** Run `latency_budget()`. The chapter's ranges are
80-160 ms audio chunks for streaming recognition, 100-500 ms for the LLM, and
100-200 ms for synthesized speech. It puts human turn-taking at about
200-400 ms and calls more than 1 s sluggish; the lab turns that into three bands
(natural up to 400 ms, acceptable up to 1,000 ms, sluggish above). Note what the
recordings add: the final transcript arrives 240-300 ms after the caller stops,
standing for the time a recognizer waits to be sure the caller has finished. That
is longer than one audio chunk. An offline recognizer, which processes the whole
recording afterwards, totals 800 + 300 + 100 = 1,200 ms here. Telephone and
network time are left out, so real turns are slower. *Why this matters:* latency
is a sum, and only stages that overlap can shorten it.

**Step 4: look for a better guess.** Run `show_turn("U1", BOOSTED_TERMS)`.
**Word boosting** gives a bonus to hypotheses that contain words you listed. The
chapter describes it as score = acoustic + language model + boost. The top guess
("chlorine mean") totals -32.0. The correct one totals -38.5 and contains one
boosted term. **Before you read on, work out which boost values make the correct
one win.** Real Riva applies the bonus inside beam-search decoding, on a score
scale that depends on the model, so no number from this lab carries over to a
real service. *Why this matters:* a bonus reorders candidates. It cannot supply
evidence the audio does not contain.

<details>
<summary>Answer to Step 4</summary>

Any boost above 6.5, because -38.5 + boost must be greater than -32.0.

</details>

**Checkpoint:** run `python3 test_lab.py`. The five `TestGuided` and
`TestGuidedFailClosed` tests pass, 21 tests report `ERROR` with
`NotImplementedError: TODO n`, and two `TestLive` tests are skipped. The summary
line reads `FAILED (errors=21, skipped=2)`. The errors are your worklist.

## You Do: four functions

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

- **TODO 1, `normalize(text) -> list[str]`.** In this order: apply Unicode NFKC,
  then lowercase; split on whitespace; strip leading and trailing
  `string.punctuation` from each word and drop empty words; replace a word found
  in `EQUIV` with its value split on spaces. Never convert between digits and
  words. Apostrophes inside a word stay.
- **TODO 2, `align(ref, hyp) -> Alignment`.** Build the full Levenshtein table
  with unit costs and walk back from the end, preferring the diagonal step
  whenever the table allows it, then deletion, then insertion. `Alignment` is
  provided: `subs, dels, ins, n_ref, ops`, with `errors` and `wer` worked out for
  you. `ops` runs first word to last as `(op, ref_word, hyp_word)`, where `op` is
  `=`, `S`, `D`, or `I` and `None` marks the missing side. Raise `ValueError` for
  an empty reference. WER can exceed 1.0.
- **TODO 3, `rescore_nbest(nbest, boosted_terms, boost) -> dict`.** Raise
  `ValueError` for an empty list, then call `check_scores(nbest, boost)`. A
  hypothesis gets `hits` = the sum over the terms of
  `count_phrase(normalize(text), normalize(term))`, and
  `score = round(acoustic + lm + boost * hits, 6)`. Return a *copy* of the best
  one with `score` and `boost_hits` added. A later hypothesis wins only with a
  strictly greater score, so a tie keeps the recognizer's order. A negative boost
  is allowed.
- **TODO 4, `turn_latency(events, speech_end_ms, policy="final", min_stability=0.9, llm_ms=LLM_MS, tts_first_ms=TTS_FIRST_MS) -> TurnTiming`.**
  Raise `ValueError` for an unknown policy. Call
  `check_timing(events, speech_end_ms, min_stability, llm_ms, tts_first_ms)`,
  which rejects missing, negative, or non-finite numbers. Then raise `ValueError`
  if there are no events, if `t_ms` ever decreases, or if there is no final
  result. Call the first final result `F`.
  - Policy `"final"`: the agent starts at `F`'s time.
  - Policy `"early"`: take the first interim before `F` whose `stability` is at
    least `min_stability` (`None` or `0.0` means "not set").
    - No such interim: behave like `"final"`.
    - Its normalized text equals `F`'s: start at the interim's time, and
      `first_audio = max(start + llm_ms, F time) + tts_first_ms`. The agent never
      speaks before the final result confirms that the caller stopped.
    - Otherwise: set `restarted=True` and `wasted_llm_calls=1`, and start at
      `F`'s time.
  - In every other case, `first_audio = start + llm_ms + tts_first_ms`.
  - `latency_ms = first_audio - speech_end_ms`, `band = band(latency_ms)`, and
    `committed_text = " ".join(normalize(F's transcript))`.

Then run the two provided reports, `boost_sweep()` and `scorecard()`. They use
your four functions.

### Optional: let a model fill the work order

If you have a model (`llm` in the notebook), run `slot_demo(llm)` after TODO 3.
It asks the model for `item`, `issue`, and `distance_ft` from three final
transcripts and marks each field MATCH or DIFF against what the caller really
said: three calls, six if every reply needs a retry. Read the U5 result with
care. A model that reports 15 feet has done its job faithfully, and the work
order is still wrong. A reply that cannot be read counts as DIFF. Nothing in the
Self-Check depends on this step.

### Hint Ladder

**Hint 1 (Gentle):** A metric is a contract about what counts as the same word,
and a policy is a contract about when text is trusted. For each TODO, decide what
you compare, and when.

**Hint 2 (Moderate):** TODO 1 is a four-step loop. TODO 2 is the classic
edit-distance table, kept whole so you can walk back through it (the provided
`edit_distance` keeps only two rows, so it cannot). TODO 3 is a max with a strict
`>`. TODO 4: find the final result first, then search only the interims before
it.

**Hint 3 (Strong):**

- TODO 2 walk-back, with table `d`, reference `r`, hypothesis `h`:
  `while i > 0 or j > 0:`
  - if `i > 0 and j > 0 and d[i][j] == d[i-1][j-1] + (r[i-1] != h[j-1])`, record
    `=` or `S` and step both;
  - elif `i > 0 and d[i][j] == d[i-1][j] + 1`, record `D` and step `i`;
  - else record `I` and step `j`;
  - finally, reverse the list.

  Check: `align(["a", "b"], ["b", "c"])` gives 2 substitutions, not a deletion
  and an insertion.
- TODO 4 candidates:
  `[e for e in events if not e["is_final"] and e["t_ms"] < F["t_ms"] and (e["stability"] or 0) >= min_stability]`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] The run ends with `Ran 28 tests` and `OK (skipped=2)`: all 26 offline tests
      print `ok` (5 guided, 4 for TODO 1, 5 for TODO 2, 5 for TODO 3, 6 for
      TODO 4, and 1 scorecard test that needs all four), with no edits to
      `test_lab.py`.
- [ ] `boost_sweep()` prints exactly these figures. WER is for the whole set:
      total errors over 54 reference words.

| Boost | WER (errors/words) | Term misses | False terms | Change |
|---|---|---|---|---|
| 0 | 14.8% (8/54) | 3/3 | 0 | none |
| 5 | 14.8% (8/54) | 3/3 | 0 | none |
| 10 | 11.1% (6/54) | 2/3 | 0 | U1 fixed; U2 tie at -33.0, earlier rank kept |
| 20 | 5.6% (3/54) | 1/3 | 0 | U1 fixed; U2 fixed |
| 40 | 9.3% (5/54) | 1/3 | 1 | U1 fixed; U2 fixed; U4 broken (S1 D1 I0) |

- [ ] `scorecard()` prints these five rows, with no `TODO` message:

| Configuration | WER | Term misses | False terms | p50 ms | max ms | natural/acceptable/sluggish | wasted LLM calls |
|---|---|---|---|---|---|---|---|
| streaming, no boost, wait for final | 14.8% (8/54) | 3/3 | 0 | 660 | 700 | 0/6/0 | 0 |
| streaming, boost 20, wait for final | 5.6% (3/54) | 1/3 | 0 | 660 | 700 | 0/6/0 | 0 |
| streaming, boost 20, early commit >= 0.90 | 5.6% (3/54) | 1/3 | 0 | 360 | 680 | 4/2/0 | 1 |
| streaming, boost 20, early commit >= 0.60 | 5.6% (3/54) | 1/3 | 0 | 660 | 700 | 2/4/0 | 4 |
| offline batch, no boost | 13.0% (7/54) | 3/3 | 0 | 1200 | 1200 | 0/0/6 | 0 |

The `p50` column is the nearest-rank median of the six latencies. The U2 tie is
visible with `show_turn("U2", BOOSTED_TERMS, boost=10)`.

Optional, and not part of success: `python3 test_lab.py --live` (in Colab,
`%run test_lab.py --live`) adds two checks on a real model, at most 12 calls.
Each needs 2 good replies out of 3. Without a model they are skipped.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The last report cell runs the
reference solution's `boost_sweep()` and `scorecard()`. Cells that use unfinished
TODOs just say which TODO they are waiting for. Read the two tables and the
"Still wrong" lines, then answer:

1. Which configuration should run on live calls, and why not offline?
2. Why not boost 40, if more boost means more domain words?
3. Which remaining error should block automatic filing of a work order, and what
   control catches it?
4. The chapter's curation example keeps 800 million of 5 billion documents. What
   share is that, and why might the smaller set train a better model?

<details>
<summary>Answers</summary>

1. Streaming with boost 20 and early commit at 0.90 or higher: 5.6% WER, 1 of 3
   domain terms missed, median 360 ms (the slowest turn is 680 ms). Offline is
   13.0% WER at 1,200 ms on every turn. That suits quality review after the
   call, not the live line.
2. WER rises to 9.3% because U4's "high rent" becomes "hydrant". A crew could be
   sent to inspect a hydrant nobody mentioned.
3. U5, where "50" became "15". That is only 10% WER for the turn, and boosting
   cannot know which number the caller meant. The agent should read numbers and
   locations back to the caller and wait for a yes. U3 ("hydrant" heard as "high
   rant") needs more than a bigger boost, for example a custom language model,
   followed by a new measurement.
4. 16% (the chapter says 17%). Raw collections over-represent duplicates and
   noise, and the chapter argues that curation costs tens of GPU-hours against
   thousands for training. Both are the chapter's figures, not results of this
   lab.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the scorecard your run printed: "Here is a scorecard of speech
configurations for a voice agent. Which should we pilot, how should the agent
confirm numbers, and what one metric should we watch?"

## Independent challenge (optional, no solution provided)

1. **Real recognition, your own voice only.** Read the six reference sentences
   into mono 16-bit WAV files. Your audio is sent to NVIDIA's hosted service, so
   record nothing else and check your program's rules first. In a separate
   environment, `pip install nvidia-riva-client` (2.28.0 on PyPI when this lab
   was written) and clone `nvidia-riva/python-clients`. Open an offline-capable
   speech model on build.nvidia.com, get a key, and run:

   ```bash
   python python-clients/scripts/asr/transcribe_file_offline.py \
     --server grpc.nvcf.nvidia.com:443 --use-ssl \
     --metadata function-id "<from the model's API page>" \
     --metadata authorization "Bearer $NVIDIA_API_KEY" \
     --input-file U1.wav
   ```

   Run it again with `--boosted-lm-words chloramine --boosted-lm-words hydrant
   --boosted-lm-score <value>`. Take the value from the documented range for
   *your* model: NVIDIA's current Speech NIM page gives -200 to 200 for CTC
   models and Nemotron ASR Streaming, and 0.5 to 2.0 for other RNNT and TDT
   models, and some models have no boosting. This lab did not test whether any
   hosted model applies the boost, so compare the two outputs. Score both with
   your `align`.
2. **Curation funnel (standard library).** On seeded synthetic transcripts,
   chain a language heuristic, a minimum word count, a symbol-ratio noise score
   (a stand-in for perplexity), `[EMAIL]` and `[PHONE]` placeholders, and exact
   deduplication (reuse your Lab 6.3A code). Print how many records survive each
   stage.
3. **NeMo Curator on a GPU:** build the same funnel with its Ray-based pipeline
   API (version 25.09 and later), not the removed `DocumentDataset` API that the
   chapter's example uses.
4. **First audio from speech synthesis:** run
   `python-clients/scripts/tts/talk.py` with and without `--stream` and time the
   first audio. If your voice model supports SSML, compare two prosody settings.
5. **Scaling arithmetic:** starting at 5 replicas and adding 100% every 15
   seconds, how long until you reach 100?

## Key Points

- WER is (substitutions + deletions + insertions) divided by reference words,
  totalled over the whole set, with one normalization applied to both sides.
  Formatting alone moved this set from 14.8% to 16.7%, and averaging the six
  per-call rates would report 15.7%.
- Domain terms need their own error rate: 14.8% WER hid the fact that all 3 of
  them were missed.
- Boosting favors listed words; it cannot create evidence. In this lab it only
  reorders the N-best list, so a missing candidate (U3) stays missing. A real
  decoder boosts during its search and may surface more, but still needs the
  audio to support the word.
- Too much boost turns "high rent" into "hydrant". On these six calls the useful
  range is above 10 and up to 25. You chose it by looking at the answers, so
  check it on new calls before you trust it.
- Acting early on stable interims cut the median wait from 660 to 360 ms for one
  wasted LLM call. A low threshold wasted four calls and gained nothing.
  Stability is not correctness: in U5 the stable interim was right and the final
  result changed it to the wrong number.
- Offline recognition was 1.85 points more accurate than unboosted streaming but
  took 1,200 ms per turn: use it for review, not for conversation.
- Six calls are enough to learn the arithmetic, not to approve a launch.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Normalize and compute WER with S, D, I | 7.5: ASR accuracy as word error rate, plus domain terminology | We Do, Step 2; TODO 1 and 2 | `test_lab.py::TestTodo1Normalize`, `TestTodo2Align` |
| Boost N-best lists and read the sweep | 7.5: Riva word boosting and its limits | We Do, Step 4; TODO 3; `boost_sweep()` | `TestTodo3Rescore`, including `test_todo3_boost_sweep_numbers` |
| Turn latency under two policies | 7.5: streaming versus offline recognition; 7.5: voice-agent latency budget | We Do, Steps 1 and 3; TODO 4 | `TestTodo4Latency`, including `test_todo4_policy_summary` |
| Choose a configuration and name the residual risk | All four items | `scorecard()`; Analyst path | `TestTodoScorecard`; Analyst questions 1 to 3 |

## Further reading

- NVIDIA, "How do I boost specific words at runtime with word boosting?"
  (archived Riva 2.24 documentation),
  <https://docs.nvidia.com/deeplearning/riva/archives/2-24-0-1/tutorials/asr-wordboosting.html>.
- NVIDIA, "Customizing ASR Models," Speech NIM Microservices,
  <https://docs.nvidia.com/nim/speech/latest/asr/customization/customization.html>.
- `riva_asr.proto`, the message definitions for interim and final results,
  <https://github.com/nvidia-riva/common/blob/main/riva/proto/riva_asr.proto>.
- NVIDIA Riva Python clients,
  <https://github.com/nvidia-riva/python-clients>.
- NVIDIA, "NeMo Curator Migration Guide: Dask to Ray,"
  <https://docs.nvidia.com/nemo/curator/about/release-notes/migration-guide>.
