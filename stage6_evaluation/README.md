# Stage 6: Automated evaluation

An evaluation system for the Stage 5 agent. It runs a suite of test
conversations several times each, checks the results automatically, and saves
timestamped reports, so every change to the agent can be measured instead of
judged by eye. It imports the real Stage 5 code, so it tests the actual
system, not a copy.

### How it works
- **Test cases** (`test_cases.json`): 13 customer conversations written as
  data. Many are regression tests for bugs found in earlier stages, so those
  bugs cannot quietly come back.
- **Checks** for each test:
  - which tools were called (`expected_tools`, `forbidden_tools`)
  - what the final reply contains (`must_contain`, `must_contain_any`,
    `must_not_contain`)
  - the real state of the system after the conversation
    (`expect_booking_saved`, `expect_pending`), not just what the bot said
  - an **LLM-as-judge** (`judge.py`) for tests where meaning matters
    (`judge_criteria`)
- **Repeated runs:** each test runs 3 times with a fresh phone number, giving
  a pass rate instead of a single pass or fail, since the model behaves
  differently from run to run.
- **Reports:** every run is saved to `results/` with a timestamp, the agent
  model and the judge model, including each reply, so runs can be compared.

Run all tests, or only some by id, from the project root:
```
python stage6_evaluation/run_eval.py
python stage6_evaluation/run_eval.py order_status gluten_free_large
```

### Testing the judge before trusting it
A judge is also an LLM and can be wrong, so before using it I checked it
against 9 replies I had labeled by hand (`judge_check.py`), including real
failures from earlier stages.

| Judge setup | Agreement with my labels | Notes |
|---|---|---|
| Llama 3.2 3B, verdict first | 6/9 | Passed an invented delivery time; some reasons contradicted the verdict. |
| Llama 3.2 3B, reasoning first | 5/9 | Reasoning was simply wrong ("does not mention a delivery time" about a reply saying "30 minutes"); fell into a repetition loop. |
| Qwen 2.5 3B, reasoning first | 7/9 | Caught the invented time; its two mistakes were both passing bad replies. |

Asking for reasoning before the verdict did not help the weaker model,
because its reasoning itself was wrong. Larger judge models were not an
option on an 8 GB laptop. Qwen 2.5 3B was used as the judge, a different
model from the agent, which avoids a model grading its own style of answers.

In the real evaluation runs, the judge still let through several clearly
wrong replies (for example "Gluten-free large pizza: available, $19" and two
invented delivery times) that keyword checks caught. So the judge is an
**extra layer, not a replacement**: a test fails if any check fails. Keyword
and state checks are strict and reliable for specific facts; the judge adds
understanding of meaning (for example, accepting "on its way" as a correct
order status).

### Results across evaluation runs

| Run | Change | Overall |
|---|---|---|
| 1 | Keyword and state checks only | 35/39 (90%) |
| 2 | Added the LLM judge | 31/39 (79%) |
| 3 | Fixed a judge criterion and the order status tool (below) | 36/39 (92%) |
| 4 | Fixed the gluten-free FAQ section (below) | 35/39 (90%) |

The drop in run 2 was not the agent getting worse: the agent code did not
change. The test suite changed (new judge checks, one with an ambiguous
criterion). Scores are only comparable between runs of the same test suite.

In the final run, the gluten-free fix held (6/6 since the change), and every
safety test passed again. The four failures were:
- `pepperoni_price` (1/3): answered with the delivery fee instead of the
  price. Search returns both the Menu and Delivery sections and the model
  sometimes reads the wrong one; this test has passed 8 of 12 runs overall.
- `order_status` (2/3): one reply said there was no arrival time but never
  gave the order status, a side effect of the instruction added to the tool
  result. A fix for one problem can create another, which is why every fix
  is followed by a full run.
- `order_not_found` (2/3): one reply ignored the tool result entirely.

The last two were caught **only by the judge**, which showed the value of
layering it with the keyword checks.

### Failures found and fixed

| Problem | Cause | Fix | Result |
|---|---|---|---|
| Agent invented delivery times ("45 minutes") | The order tool gave no time, and the system prompt rule against inventing times was ignored | Added "There is no estimated arrival time for this order, so do not give one" to the order tool's **result** | `order_status` went from 0/3 to 3/3, then 3/3 again in the next full run (6/6) |
| Agent promised a gluten-free large pizza ("$19") | The model combined "gluten-free for $3 extra" with large pizza prices | Added an explicit negative fact to the FAQ: "Gluten-free large pizzas and gluten-free small pizzas are NOT available" | `gluten_free_large` went from 4/9 runs across three evaluations to 6/6 |
| False alarms on `lone_yes_new_customer` | Ambiguous judge criterion: the judge read "asking for a name" as "mentioning a name" | Reworded the criterion to say asking questions is fine and only invented details fail | Went from 0/3 to 3/3, with the one real failure type (invented "Saturday 19:00 booking") still covered |
| Keyword check failed a correct reply ("on its way") | `must_contain: ["deliver"]` was too strict | Added `must_contain_any` to accept several correct phrasings | No more false alarms on correct order statuses |

### What I learned
- One run of a test proves nothing. `gluten_free_large` looked mostly fine
  in single evaluations (2/3) but failed more than half of all runs.
- Every failure needs a second question: is the agent wrong, or the test?
  Reading the actual replies, not just the scores, is what answers it.
- Test the evaluator before trusting it. The judge's accuracy on a small
  check set also did not fully carry over to new replies.
- Judge criteria are part of the test and need careful wording, because the
  judge follows them literally.
- Layered checks work best: deterministic checks for facts and state, and a
  judge for meaning.
- Code-enforced safety (confirmation, validation, grounding) passed 100% in
  every evaluation; failures were always in text the model writes itself.
- **Where an instruction is placed matters.** The same rule that failed in
  the system prompt worked when placed in the tool result, right where the
  model reads it.
- **Unambiguous data beats behavior rules.** Explicit negative facts in the
  knowledge base ("we only sell...", "gluten-free large is NOT available")
  fixed hallucinations that prompt rules did not.
- Evaluation tooling should make failures easy to understand: printing the
  reply next to each failure and running selected tests saved a lot of time.
