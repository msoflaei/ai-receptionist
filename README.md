# AI Receptionist

A customer-service AI agent built step by step, from a basic chatbot to an
agent that works over SMS and phone, with evaluation and DSPy optimization.
The fictional business is Tony's Pizza.

## Setup

1. Install [Ollama](https://ollama.com) and download the model:
   `ollama pull llama3.2`
2. Create the environment and install the requirements:
    - conda create -n ai-receptionist python=3.11 -y
    - conda activate ai-receptionist
    - pip install -r requirements.txt
3. Run a stage from the project root, for example:
   `python stage2_agent_from_scratch/agent.py`

---

## Stage 1: Basic chat

A command-line chatbot using a local LLM (Llama 3.2 3B via Ollama), in
`stage1_basic_chat/chat.py`.

### What I learned
- How an LLM API call works, with system, user and assistant roles.
- The model is stateless: its "memory" is just the message history that is
  sent on every call. Sending only the latest message made it forget my name.
- The system prompt controls behavior, but models can still hallucinate.

### Observation
When asked "Do you deliver?" (not in the system prompt), the model pretended
to check with a manager and invented an answer. Adding the delivery
information to the system prompt fixed it. Lesson: models hallucinate when
information is missing, which is why later stages add tools, retrieval and
evaluation.

---

## Stage 2: Agent from scratch

An agent with tool calling, built without any framework. The model can check
order status and book tables. The agent loop is written by hand in
`stage2_agent_from_scratch/agent.py`, and the tools and their descriptions are
in `stage2_agent_from_scratch/tools.py`.

### How it works
1. The model receives the conversation plus descriptions of the available tools.
2. It either answers directly or requests one or more tool calls.
3. My code runs the requested tools and sends the results back to the model.
4. This repeats until the model gives a final answer (with a limit of 5 steps).

### Test results (Llama 3.2 3B via Ollama)

| # | Test | Result |
|---|------|--------|
| 1 | "Where is my order 1002?" | Correct tool call, but the bot invented a 20–30 minute delivery estimate that was not in the tool result. |
| 2 | "Can you check order 9999?" | Correct tool call; politely reported that the order was not found. |
| 3 | Booking with all details | Booked correctly. The model sent `people` as a string despite the schema saying integer, and called the booking number a "table number". |
| 4 | "Book me a table for Friday." | **Bug:** the model called `book_table` with an empty name, empty time and 0 people, and the invalid booking was saved. |
| 5 | "What time do you close?" | Correct answer, but only after an unnecessary tool call using "close time" as an order ID. |
| 6 | "Check orders 1001 and 1003." | Called the tool twice in one step (parallel tool calling) and answered correctly. |

### Fixes and results
- **Validation inside the tool:** `book_table` now checks every argument and
  refuses to save a booking with missing information, returning a message that
  tells the model what to ask for. Result: the invalid booking was blocked, and
  the bot asked the customer for the name, time and number of people. In the
  rerun the model sent `None` instead of empty strings, and validation caught
  both cases.
- **Type conversion:** `people` is converted to an integer, since the model
  does not always follow the schema types.
- **Prompt rule against invented details:** added "Never invent times, prices,
  or estimates" to the system prompt. Result: did not help. The bot still
  invented a delivery estimate (30–45 minutes), misreported "out for delivery"
  as "being prepared", and offered a tracking feature that does not exist.

### Open issue
The model adds details that are not in tool results, even when told not to.
Possible solutions to explore: putting the real information (such as an
estimated delivery time) in the order data, trying a stronger model, and
measuring how often this happens with automated evaluation in Stage 6.

### What I learned
- An agent is a loop: the model requests a tool, my code runs it, the result
  goes back to the model, and this repeats until a final answer.
- The model never runs code itself; it only produces structured tool requests.
- **Never trust the model's arguments.** The prompt said not to book without
  all details, and the model did it anyway.
- **Code fixes are reliable; prompt fixes are not.** Validation blocked the bad
  booking every time, while the prompt rule did not stop invented details.
- Tool results should be written for the model to read, including what to do
  next when something fails.
- Small models make unnecessary tool calls and add details that aren't in tool
  results. Each extra call adds latency, which matters for phone conversations.
- These failures are hard to catch by chatting manually, which is why later
  stages add automated evaluation.


---

## Stage 3: Agent with LangChain

The same agent as Stage 2, rebuilt with LangChain v1's `create_agent`, in
`stage3_langchain_agent/`. Same model, same data, same system prompt, so the
two versions can be compared directly.

### What the framework replaced
| Stage 2 (from scratch) | Stage 3 (LangChain) |
|---|---|
| Hand-written JSON descriptions for each tool | `@tool` decorator builds them from the function name, docstring and type hints |
| `run_tool` function to find and call tools | Handled by the framework |
| `run_agent` loop: call model, save tool requests, parse JSON, run tools, match `tool_call_id`, repeat | `create_agent(...)` |
| `messages` list managed by me | `InMemorySaver` checkpointer, keyed by `thread_id` |
| `MAX_STEPS` | `recursion_limit` (raises `GraphRecursionError`, which I catch) |
| Lines of code: 200| Lines of code: 122 |

### What the framework hid
- The agent loop is no longer visible, so I could not add print statements
  inside it. To see what the agent did, I read the returned messages after
  each turn.
- Validation is still my responsibility. The framework checks argument types
  but not whether the values make sense.

### Test results (Llama 3.2 3B via Ollama)

| # | Test | Result |
|---|------|--------|
| 1 | "Where is my order 1002?" | Correct tool call, but again invented a delivery estimate (20–25 minutes). |
| 2 | "Can you check order 9999?" | Correct tool call; politely reported that the order was not found. |
| 3 | Booking with all details | Booked correctly. Again called the booking number a "table number". |
| 4 | "Book me a table for Friday." | **Bug:** the model filled the missing fields with fake values ("your name", "No time specified", 2 people). These passed validation, which only checks for empty values, and the booking was saved. |
| 5 | "What time do you close?" | **Serious bug:** the agent booked a table. Because the previous turn asked for a booking time, the model treated "10pm" as the answer and made a booking the customer never asked for. |
| 6 | "Check orders 1001 and 1003." | Called the tool twice correctly, but only reported one of the two results. |

### Comparison with Stage 2
This run looked worse than Stage 2 in tests 4 and 5, but with the same model
and prompt, this does not prove the framework is worse: the model's behavior
varies between runs. A fair comparison needs each test repeated many times,
which is what the automated evaluation in Stage 6 will do.

### Open issues
- **Fake argument values:** checking that a field is not empty is not enough;
  the model can invent plausible-looking values.
- **Unrequested actions:** conversation memory led the agent to make a booking
  from an unrelated question.
- **Planned fix:** require explicit customer confirmation before any booking,
  checked in code rather than in the prompt. This will be added with the SMS
  interface in Stage 5 ("Reply YES to confirm").
- **Invented details** (delivery estimates) continue from Stage 2.

### What I learned
- `create_agent` runs the same loop I wrote in Stage 2. Building it by hand
  first made it clear what the framework is doing.
- With `@tool`, the docstring and type hints become the prompt the model sees.
- Frameworks save code but hide the loop, which makes debugging harder.
- A checkpointer with a `thread_id` gives each conversation its own memory.
  In Stage 5, each phone number will be its own thread.
- Memory helps the agent understand context, but it can also cause actions
  the customer did not ask for.
- Actions with real consequences (like bookings) need a confirmation step
  enforced in code.
- One run of a test is not evidence. Comparing systems requires repeated,
  automated evaluation.

---

## Stage 4: RAG with Hugging Face embeddings

The Stage 3 agent with a new `search_faq` tool that searches a knowledge base
(`faq.md`) by meaning, in `stage4_rag_agent/`. Facts like hours, prices and
delivery details moved out of the system prompt and into the FAQ file, so the
prompt now describes behavior and the knowledge base holds facts.

### How it works
1. `faq.md` is split into chunks, one per `##` section.
2. Each chunk is turned into an embedding (a vector representing its meaning)
   with the Hugging Face model `all-MiniLM-L6-v2` via `sentence-transformers`.
   This happens once at startup.
3. When the agent calls `search_faq`, the question is embedded with the same
   model and compared to every chunk using cosine similarity.
4. The top 2 chunks scoring at least `MIN_SCORE` are returned to the model.
   If none pass, the tool tells the model there is no information.

`knowledge.py` can be run on its own to test retrieval without the agent:
`python stage4_rag_agent/knowledge.py`

### Improving retrieval
The first version of the FAQ had problems: "Can you bring food to my house?"
did not find the Delivery section, and a real answer (allergies, 0.26) scored
lower than an unrelated question (sushi, 0.35), so no threshold could separate
good and bad matches. The fix was adding a "Common questions" line in everyday
language to each section, so chunks match the way customers actually ask.

| Question | Correct section | Before | After |
|---|---|---|---|
| Bring food to my house | Delivery | not in top 2 | 0.31 (2nd) |
| Open late on Saturday | Opening hours | 0.61 | 0.64 |
| Allergic to peanuts | Allergies | 0.26 | 0.46 |
| Sushi | Menu (to say "no") | 0.35 | 0.39 |
| 12 people for a birthday | Group bookings | 0.32 | 0.44 |
| Pizza arrival time | Delivery | (new) | 0.66 |
| Bitcoin | Payment (to say "no") | (new) | 0.32 |
| Weather | nothing | (new) | 0.13 |

After the fix, the worst correct match scored 0.31 and the unrelated question
scored 0.13, so `MIN_SCORE` was set to 0.2, in between.

### Agent test results (Llama 3.2 3B via Ollama)

| # | Test | Result |
|---|------|--------|
| 1 | "What time do you close?" | Correct, using `search_faq`. (In Stage 3 this question caused an unwanted booking.) |
| 2 | "How much is a large pepperoni?" | Correct ($17). The model rephrased the search query. |
| 3 | "Can I get a gluten-free large pizza?" | Correct: explained gluten-free is only available in medium. |
| 4 | "Where is my order 1002, and how long will it take?" | Partial failure: checked the order but never searched the FAQ for the delivery time, then asked for booking details. It did not invent an estimate, unlike Stages 2 and 3. |
| 5 | "Do you sell sushi?" | Correct: said the menu is only pizza, garlic bread and soft drinks. |
| 6 | "Can you bring food to my house?" | Correct. The model rewrote the query to "Do you deliver?", which matched the Delivery section directly. |
| 7 | "What's the weather like today?" | Correctly declined, but mentioned "functions" and the tool name to the customer. |

### Open issues
- **Combining tools:** the small model does not reliably use two different
  tools for one question. A more reliable fix would be including the typical
  delivery time in the `check_order_status` result.
- **Leaking internals:** the bot mentioned tool names to the customer.
- **Weak retrieval for some phrasings:** "bring food to my house" only found
  Delivery as the 2nd result. A stronger embedding model could improve this.

### What I learned
- RAG keeps facts in a separate knowledge base and retrieves only the relevant
  pieces for each question, which scales far better than a long system prompt.
- Embeddings let search work by meaning rather than keywords.
- **Test retrieval separately from the model.** When an answer is wrong, the
  first question is whether search found the right chunk.
- How chunks are written matters as much as the model. Adding customer-style
  questions to each chunk raised correct matches significantly.
- A similarity threshold only works if good and bad scores are clearly
  separated. Choosing it from real test data is better than guessing.
- Returning the top 2 results acts as a safety net when the best match is
  sometimes wrong.
- Giving the model real information reduced invented answers more than any
  prompt rule did.

---

## Stage 5: SMS agent

The Stage 4 agent turned into a web server that receives SMS messages through
a Twilio-compatible webhook, in `stage5_sms_agent/`. Each phone number gets its
own conversation, and bookings now require the customer to reply YES, enforced
in code.

### How it works
1. Twilio sends each incoming SMS to the `/sms` endpoint (FastAPI) as form
   data with `From` (the sender's number) and `Body` (the message).
2. `handle_message` first checks whether the customer has a pending booking.
   "YES" confirms it and "NO" cancels it, both handled in code without the model.
3. Any other message goes to the agent, with the phone number as the
   `thread_id`, so each customer has separate memory.
4. The reply is returned as TwiML, the XML format Twilio expects.

- The webhook was tested by simulating Twilio's requests with curl:
curl -X POST http://localhost:8000/sms
--data-urlencode “From=+15145550001”
--data-urlencode “Body=What time do you close?”

`agent.py` can also be run on its own to chat in the terminal as a test phone number.

### Safety design: confirmation and grounding
- **Bookings need a YES, checked in code.** `book_table` no longer saves
  anything; it creates a pending booking. Only a reply of exactly "YES" saves
  it, and this check runs before the model is involved, so the model cannot
  skip it. This fixes the Stage 3 bug where the agent made a booking from an
  unrelated question.
- **The confirmation message is written by code.** The model first wrote
  "Table booked... reply YES to confirm", which contradicts itself. Now the
  code builds the message from the exact data that will be saved.
- **Hidden customer context.** The phone number reaches the tools through
  LangChain's `ToolRuntime` context, which the model cannot see or change, so
  it cannot put a booking under another customer's number.
- **Grounding check on the name.** When a new number sent only "YES", the
  model invented a whole booking for "John Doe" on Friday at 20:00. The
  confirmation step stopped it from being saved, but a customer could reply
  YES without reading. `book_table` now checks that the name appears in
  something the customer actually typed. Only the name is checked, because
  days and times are often reformatted legitimately ("8pm" becomes "20:00").

### Test results (Llama 3.2 3B via Ollama)
| Test | Result |
|------|--------|
| Booking with all details, then YES | Confirmed in code, without calling the model. |
| YES from a different number | Not confirmed: each number has its own pending bookings and memory. |
| YES from a brand-new number | Model tried to invent a booking ("John Doe"); after adding the grounding check, no booking was prepared. |
| Booking with missing details over several messages | Validation caught missing fields, and the booking completed once all details were given. |
| Reply "no" to a pending booking | Cancelled in code with a clear message (originally the "no" went to the model and produced a confusing reply about delivery). |
| "What time do you close?" | Answered from the FAQ, with no unwanted booking. |

### Open issues
- **Wrong tool for bookings:** "Book me a table for Friday" often goes to
  `search_faq` first, even after clarifying the tool descriptions.
- **Forgetting details:** the model sometimes drops details the customer gave
  in an earlier message (for example, the day).
- **Memory mismatch:** when code replaces or handles a reply (the confirmation
  message, YES and NO), the agent's memory does not record it, so what the
  agent remembers can differ from what the customer saw.
- **Awkward replies to messages with no context,** such as a lone "YES" from
  a new number.
- **Not connected to a real phone number:** the Twilio connection was tested
  with simulated requests rather than a live number.

### What I learned
- A webhook turns the agent into a service that other systems can call.
- Each channel needs its own prompt rules: SMS replies must be short and plain text.
- Any action with real consequences should be confirmed by the customer, and
  that confirmation must be checked in code, not by the model.
- Information the model must not control (like who the customer is) should
  come from the server through hidden context.
- Grounding checks catch values the model invents, but they must be designed
  carefully so they do not reject legitimate inputs.
- Testing each layer separately (agent in the terminal, then the server with
  curl) made it easy to find where each problem came from.

### Voice agent

`voice.py` adds a local voice interface using the same `handle_message`
function as the SMS server:

microphone → Whisper (`openai/whisper-base.en` via Hugging Face `transformers`)
→ agent → macOS `say` (text-to-speech)

Run it with `python stage5_sms_agent/voice.py`. Each turn records 6 seconds
from the microphone. `handle_message` takes a `channel` argument so the
confirmation is worded "Say yes to confirm" on voice, and punctuation is
stripped so Whisper's "Yes." counts as a confirmation.

#### Latency (on a MacBook Air, Llama 3.2 3B via Ollama)
| Step | Typical time |
|------|--------------|
| Speech-to-text (Whisper) | 1–2 s (5.8 s on the first call while warming up) |
| Agent | 10–14 s |
| "Yes" confirmation (handled in code, no model call) | 0.0 s |

The agent is the bottleneck: each tool-using question needs two model calls,
each processing the system prompt, tool descriptions and FAQ chunks. Real
voice agents aim for about one second. Ways to reduce latency include faster
hosted models, shorter prompts and tool results, streaming the reply,
filler phrases while tools run, voice activity detection instead of
fixed-length recordings, and handling common requests in code.

#### Voice test results
| Test | Result |
|------|--------|
| "What time do you close?" | Correct. |
| "How much is a large pepperoni?" | Correct price, but listed all sizes instead of only the large. |
| Booking over two spoken turns, then "Yes." | Worked: the agent remembered details from the first turn, and the "Yes." was confirmed in code. |
| "Can you bring food to my home?" | Correct; the model rewrote the query to "Do you deliver?". |
| Silence | **Bug:** Whisper hallucinated hundreds of dots (taking 27 s), and the agent treated them as a message and re-answered the previous question. Total delay: 46 s. |

#### Fixes
- Limited Whisper's output with `max_new_tokens` to stop runaway generation.
- Transcripts with no letters are treated as silence and never reach the agent.
  Result: silence now shows "I didn't hear anything" and nothing is sent to
  the agent, instead of the previous 46-second delay and repeated answer.
  Normal speech still works with the filter.

### Open issues
- **Wrong tool for bookings:** "Book me a table for Friday" often goes to
  `search_faq` first, even after clarifying the tool descriptions.
- **Forgetting details:** the model sometimes drops details the customer gave
  in an earlier message (for example, the day).
- **Memory mismatch:** when code replaces or handles a reply (the confirmation
  message, YES and NO), the agent's memory does not record it, so what the
  agent remembers can differ from what the customer saw.
- **Awkward replies to messages with no context,** such as a lone "YES" from
  a new number.
- **Small formatting issues:** a double period in "8 p.m..", and answers that
  include more information than asked.

### Limitations
- **Latency:** each agent turn takes 10–14 seconds with a local 3B model on a
  laptop. This is acceptable for SMS but far too slow for a phone call, where
  replies should come in about one second.
- **Not tested with a live phone number:** the webhook was tested by
  simulating Twilio's requests with curl. A live deployment would also need
  replies within Twilio's webhook timeout (about 15 seconds), which slow agent
  turns come close to. In production, the usual solution is to reply to
  Twilio immediately and send the agent's answer afterwards through Twilio's
  API.

### What I learned
- A webhook turns the agent into a service that other systems can call.
- Keeping the agent separate from the channel let SMS and voice share all the
  same logic and safety checks.
- Each channel needs its own rules: SMS replies must be short and plain text,
  and voice needs different wording and messier input handling.
- Any action with real consequences should be confirmed by the customer, and
  that confirmation must be checked in code, not by the model.
- Information the model must not control (like who the customer is) should
  come from the server through hidden context.
- Grounding checks catch values the model invents, but they must be designed
  carefully so they do not reject legitimate inputs.
- Latency matters far more on voice than on SMS, and measuring each step
  showed the model calls are the bottleneck. The fastest model call is the one
  you don't make.
- Speech recognition can produce text from silence or noise, so input must be
  validated before it reaches the agent, just as the agent's output is
  validated before it reaches the database.
- Testing each layer separately (agent in the terminal, then the server with
  curl, then voice) made it easy to find where each problem came from.


---

## Stage 6: Automated evaluation

An evaluation system for the Stage 5 agent, in `stage6_evaluation/`. It runs
a suite of test conversations several times each, checks the results
automatically, and saves timestamped reports, so every change to the agent
can be measured instead of judged by eye. It imports the real Stage 5 code,
so it tests the actual system, not a copy.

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
  - an **LLM-as-judge** for tests where meaning matters (`judge_criteria`)
- **Repeated runs:** each test runs 3 times with a fresh phone number, giving
  a pass rate instead of a single pass or fail, since the model behaves
  differently from run to run.
- **Reports:** every run is saved to `results/` with a timestamp, the agent
  model and the judge model, including each reply, so runs can be compared.

Run all tests, or only some by id:
- python stage6_evaluation/run_eval.py
- python stage6_evaluation/run_eval.py order_status gluten_free_large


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
| Agent invented delivery times ("45 minutes") | The order tool gave no time, and the system prompt rule against inventing times was ignored | Added "There is no estimated arrival time for this order, so do not give one" to the order tool's **result** | `order_status` went from 0/3 to 3/3, then 3/3 again in the full run (6/6) |
| Agent promised a gluten-free large pizza ("$19") | The model combined "gluten-free for $3 extra" with large pizza prices | Added an explicit negative fact to the FAQ: "Gluten-free large pizzas and gluten-free small pizzas are NOT available" | `gluten_free_large` went from 4/9 runs across three evaluations to 3/3 |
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


---

## Stage 7: Intent router optimized with DSPy

An intent router, built and optimized with DSPy, in `stage7_dspy/`. It
classifies each customer message as `order_status`, `booking`,
`restaurant_info` or `other`. This addresses an open issue from Stage 5,
where the agent confused what the customer wanted (for example, sending
"Book me a table for Friday" to the FAQ search).

### How DSPy works here
- **Signature** (`ClassifyIntent`): declares the input (`message`) and the
  output (`intent`, restricted to the four values), with no hand-written
  prompt. DSPy turns it into a prompt.
- **Metric** (`intent_is_correct`): an exact match between the predicted and
  labeled intent. The optimizer learns whatever the metric rewards.
- **Data** (`intent_data.json`): 40 hand-labeled messages, split into 20
  training and 20 dev examples. The optimizer only sees the training set; all
  accuracy numbers are measured on the dev set, so they reflect messages the
  optimizer never saw.
- **Optimizer** (`BootstrapFewShot`): runs the model on training examples,
  keeps the ones it gets right as demonstrations, adds labeled examples, and
  places them in the prompt. The optimized program is saved to
  `optimized_router.json`.

Run it with `python stage7_dspy/router.py`. It prints every mistake and the
final prompt DSPy built (`dspy.inspect_history`).

### Experiments (one change at a time)

| Version | Dev accuracy |
|---|---|
| Label names only, no examples (baseline) | 13/20 (65%) |
| + DSPy examples, training data in file order | 14/20 (70%) |
| + shuffled training data | 16/20 (80%) |
| + examples taken directly from labels (`max_labeled_demos=8`) | 16/20 (80%), different mistakes |
| Category descriptions, no examples (new baseline) | 18/20 (90%) |
| Category descriptions + DSPy examples | 19/20 (95%) |

What each step revealed:
- **Data order shaped the optimizer.** The data file was sorted by intent,
  and `BootstrapFewShot` stops once it has enough examples, so the first
  optimized prompt contained only order and booking examples. Shuffling the
  training data (with a fixed seed for reproducibility) fixed this.
- **Bootstrapping cannot teach the model's weakest category.** It only keeps
  examples the model already answers correctly. The model kept labeling
  restaurant questions as `other`, so no restaurant example made it into the
  prompt until labeled examples were allowed.
- **The same score can hide different behavior.** Two runs at 80% made
  different mistakes, which only reading the mistakes revealed.
- **Defining the task mattered most.** Describing what each category means
  raised the baseline from 65% to 90% with no examples. DSPy's examples then
  added 5 points.

### Remaining mistake
"Can you bring food to my house?" is classified as `other`: the same
paraphrase that was hard for embedding search in Stage 4. I did not add it
to the category descriptions, because tuning the prompt to fix a specific dev
example would make the dev set no longer an honest measure (overfitting to
the dev set).

### Practical notes
- DSPy caches model calls, so rerunning without changes reuses saved answers.
  This made the baseline a stable comparison point between experiments.
- The installed DSPy version required a non-empty `api_key` and the
  OpenAI-compatible address (`http://localhost:11434/v1`) for Ollama, unlike
  most online examples, which were written for older versions.
- A `try/except` that hid error details first made a configuration problem
  look like a 0% accurate model. Printing the error type made it obvious.

### What I learned
- DSPy separates **what** a step should do (signature, metric, data) from
  **how** the model is prompted, and optimizes the "how" automatically.
- An optimizer cannot compensate for an unclear task definition, but once the
  task is clear, it can still improve results.
- Measure on data the optimizer never saw, and do not tune to individual dev
  examples.
- Changing one thing at a time made it possible to attribute each
  improvement to a specific cause.
- Always inspect what the optimizer actually produced, not just the score.