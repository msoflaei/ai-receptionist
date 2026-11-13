# Stage 6: An LLM-as-judge that grades the agent's replies against plain-language criteria.

from langchain_ollama import ChatOllama

# JUDGE_MODEL_NAME = "llama3.2"
JUDGE_MODEL_NAME = "qwen2.5:3b"

# temperature=0 makes the judge give the most likely answer every time,
# so the same reply gets the same grade on every run.
judge_model = ChatOllama(model=JUDGE_MODEL_NAME, temperature=0)

JUDGE_PROMPT = """You are grading a reply from a pizza restaurant's customer service assistant.

Customer's last message:
{customer_message}

Assistant's reply:
{reply}

The reply must meet ALL of these criteria:
{criteria}

The reply must meet ALL of these criteria:
{criteria}

First, check each criterion one by one and briefly explain whether the reply meets it.
Then, on the very last line, write exactly one of these: VERDICT: PASS or VERDICT: FAIL"""


def judge_reply(customer_message, reply, criteria):
    """Ask the judge model whether the reply meets the criteria.
    Returns True or False for the verdict, plus the judge's reason."""
    prompt = JUDGE_PROMPT.format(customer_message=customer_message, reply=reply, criteria=criteria)
    response = judge_model.invoke(prompt)

    lines = response.content.strip().splitlines()
    if not lines:
        return False, "The judge gave an empty answer."

    # The verdict is now on the LAST line, after the judge's reasoning.
    last_line = lines[-1].upper()
    reason = " ".join(lines[:-1]).strip()

    passed = "PASS" in last_line and "FAIL" not in last_line
    return passed, reason