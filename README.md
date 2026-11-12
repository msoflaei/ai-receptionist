# AI Receptionist

A customer-service AI agent built step by step, from a basic chatbot to an
agent that works over SMS and phone, with evaluation and DSPy optimization.

## Stage 1: Basic chat
A command-line chatbot using a local LLM (Llama 3.2 via Ollama).

What I learned:
- How an LLM API call works (system, user, and assistant roles)
- The model is stateless: "memory" is just the message history sent on every call
- System prompts control behavior, but models can still hallucinate
- Observation: When asked "Do you deliver?" (not in the system prompt), the model
pretended to check with a manager and invented an answer. Adding the delivery
info to the system prompt fixed it. Lesson: models hallucinate when information
is missing, which is why later stages add tools, retrieval, and evaluation.