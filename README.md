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