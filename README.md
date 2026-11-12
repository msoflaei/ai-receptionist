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