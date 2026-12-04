# Stage 1: Basic chat

A command-line chatbot using a local LLM (Llama 3.2 3B via Ollama), in
`chat.py`.

Run it from the project root:
`python stage1_basic_chat/chat.py`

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
