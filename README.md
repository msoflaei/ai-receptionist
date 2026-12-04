# AI Receptionist: an LLM agent for customer service over SMS and voice

A customer-service AI agent for a fictional pizza restaurant, built step by
step from a basic chatbot to a tool-using agent that handles SMS and voice,
with retrieval, safety checks enforced in code, an automated evaluation
system with an LLM judge, and an intent router optimized with DSPy.

Everything runs locally on a MacBook Air (8 GB) using open-source models:
Llama 3.2 3B and Qwen 2.5 3B via Ollama, and Hugging Face models for
embeddings and speech recognition.

## Highlights

| Area | Result |
|---|---|
| Automated evaluation | 13 test conversations × 3 runs each; final run 35/39 (90%) |
| Safety (bookings, cancellations, invented bookings) | 100% of runs in every evaluation, enforced in code rather than prompts |
| Invented delivery times | 4 of 6 runs before the fix, 0 of 9 after |
| Invented gluten-free product | Passed 4 of 9 runs before the fix, 6 of 6 after |
| LLM judge, tested against hand labels | 6/9 → 5/9 (Llama 3.2) → 7/9 (Qwen 2.5), used as an extra layer, not alone |
| Intent router with DSPy | 65% → 95% on held-out examples |
| Retrieval, after rewriting knowledge chunks | Allergy question match score 0.26 → 0.46 |

## Architecture

```mermaid
flowchart LR
    SMS["SMS<br/>(Twilio webhook, FastAPI)"] --> HM
    Voice["Voice<br/>(microphone → Whisper)"] --> HM
    HM["handle_message<br/>YES / NO confirmation in code"] --> Agent
    Agent["LangChain agent<br/>Llama 3.2 via Ollama<br/>memory per phone number"] --> T1["check_order_status"]
    Agent --> T2["book_table<br/>validation, grounding check,<br/>pending until YES"]
    Agent --> T3["search_faq<br/>embedding search over faq.md"]
    Eval["Evaluation<br/>keyword + state checks<br/>+ LLM judge (Qwen 2.5)"] -.tests.-> HM
```

## How it maps to the skills in the job description

| Skill | Where it is shown |
|---|---|
| Conversational AI over phone and SMS | Stage 5: Twilio-compatible SMS webhook and a local voice pipeline (Whisper → agent → text-to-speech), with latency measurements |
| LLM-powered features | Stages 1–4: chat, tool calling, retrieval-augmented generation |
| Agents | Stage 2: agent loop built from scratch; Stage 3: rebuilt with LangChain `create_agent` |
| LLM frameworks (LangChain, Hugging Face, DSPy) | Stage 3 (LangChain/LangGraph), Stages 4–5 (Hugging Face embeddings and Whisper), Stage 7 (DSPy) |
| Tooling and evaluation for reliable production systems | Stage 6: regression test suite, repeated runs, state checks, LLM judge validated against hand labels, timestamped reports |

## Stages

Each stage folder has its own README with the design, test results and lessons.

1. [Basic chat](stage1_basic_chat/README.md): LLM API calls, system prompts, and why the model is stateless.
2. [Agent from scratch](stage2_agent_from_scratch/README.md): the agent loop written by hand, tool calling, and input validation.
3. [Agent with LangChain](stage3_langchain_agent/README.md): the same agent with `create_agent`, compared with the hand-written version.
4. [RAG with Hugging Face embeddings](stage4_rag_agent/README.md): a searchable knowledge base, and improving retrieval by rewriting chunks.
5. [SMS and voice agent](stage5_sms_agent/README.md): a webhook server, booking confirmation enforced in code, hidden customer context, grounding checks, and a voice pipeline.
6. [Automated evaluation](stage6_evaluation/README.md): test suite, LLM-as-judge, and the fixes it guided.
7. [Intent router with DSPy](stage7_dspy/README.md): signatures, metrics, and optimization measured on held-out data.

## Key lessons

- **Code-enforced safety is reliable; prompt rules are not.** Validation,
  confirmation and grounding checks passed every evaluation run, while prompt
  rules were often ignored.
- **One run of a test proves nothing.** Pass rates over repeated runs revealed
  problems that single runs hid.
- **Unambiguous data beats behavior rules.** Explicit facts in the knowledge
  base fixed hallucinations that prompt instructions did not.
- **Where an instruction is placed matters.** A rule that failed in the system
  prompt worked when placed in the tool result.
- **Test the evaluator before trusting it.** The LLM judge was checked against
  hand-labeled replies and layered with deterministic checks.
- **Define the task before optimizing it.** Describing the intent categories
  improved the router more than DSPy's optimization did.

## Quick start

Requires [Ollama](https://ollama.com) and Python 3.11.

```bash
ollama pull llama3.2
ollama pull qwen2.5:3b

conda create -n ai-receptionist python=3.11 -y
conda activate ai-receptionist
pip install -r requirements.txt
```

Run from the project root:

```bash
python stage5_sms_agent/agent.py          # chat with the agent in the terminal
python stage5_sms_agent/voice.py          # talk to the agent with your microphone
python stage6_evaluation/run_eval.py      # run the full evaluation (15–20 minutes)
python stage7_dspy/router.py              # optimize and measure the intent router
```

To run the SMS server: `cd stage5_sms_agent && uvicorn server:app --port 8000`,
then send test messages with curl (see the [Stage 5 README](stage5_sms_agent/README.md)).

## Next steps

- Connect the DSPy intent router to the agent, for example to answer
  unrelated messages instantly without running the agent, and measure the
  effect with the evaluation suite.
- Reduce voice latency (10–14 seconds per turn on a laptop) with a faster
  hosted model, streaming replies, and voice activity detection.
- Reply to Twilio immediately and send the agent's answer afterwards through
  Twilio's API, to stay within webhook timeouts.
