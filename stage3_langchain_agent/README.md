# Stage 3: Agent with LangChain

The same agent as Stage 2, rebuilt with LangChain v1's `create_agent`. Same
model, same data, same system prompt, so the two versions can be compared
directly.

Run it from the project root:
`python stage3_langchain_agent/agent.py`

### What the framework replaced
| Stage 2 (from scratch) | Stage 3 (LangChain) |
|---|---|
| Hand-written JSON descriptions for each tool | `@tool` decorator builds them from the function name, docstring and type hints |
| `run_tool` function to find and call tools | Handled by the framework |
| `run_agent` loop: call model, save tool requests, parse JSON, run tools, match `tool_call_id`, repeat | `create_agent(...)` |
| `messages` list managed by me | `InMemorySaver` checkpointer, keyed by `thread_id` |
| `MAX_STEPS` | `recursion_limit` (raises `GraphRecursionError`, which I catch) |
| Lines of code: 200 | Lines of code: 122 |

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
which is what the automated evaluation in Stage 6 does.

### Open issues
- **Fake argument values:** checking that a field is not empty is not enough;
  the model can invent plausible-looking values.
- **Unrequested actions:** conversation memory led the agent to make a booking
  from an unrelated question.
- **Planned fix:** require explicit customer confirmation before any booking,
  checked in code rather than in the prompt. This was added with the SMS
  interface in Stage 5 ("Reply YES to confirm").
- **Invented details** (delivery estimates) continue from Stage 2.

### What I learned
- `create_agent` runs the same loop I wrote in Stage 2. Building it by hand
  first made it clear what the framework is doing.
- With `@tool`, the docstring and type hints become the prompt the model sees.
- Frameworks save code but hide the loop, which makes debugging harder.
- A checkpointer with a `thread_id` gives each conversation its own memory.
  In Stage 5, each phone number becomes its own thread.
- Memory helps the agent understand context, but it can also cause actions
  the customer did not ask for.
- Actions with real consequences (like bookings) need a confirmation step
  enforced in code.
- One run of a test is not evidence. Comparing systems requires repeated,
  automated evaluation.
