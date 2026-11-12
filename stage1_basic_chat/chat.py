# Stage 1: A simple chatbot that talks to a local LLM running in Ollama.

from openai import OpenAI

# Connect to the Ollama server running on this laptop.
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # Ollama ignores the key, but the library requires one
)


MODEL_NAME = "llama3.2"

# The system prompt tells the model who it is and how to behave.
SYSTEM_PROMPT = """You are the friendly receptionist at Tony's Pizza.
Opening hours: 11am to 10pm, every day.
Address: 123 Main Street.
Delivery: Yes, within 5 km, $3 fee.
Keep your answers short and polite.
If you don't know something, say so instead of making it up."""


def get_reply(messages):
    """Send the whole conversation to the model and return its reply as text."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
    )
    reply_text = response.choices[0].message.content
    return reply_text


def main():
    # The conversation history. It starts with only the system prompt.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    print("Tony's Pizza assistant. Type 'quit' to exit.\n")

    while True:
        user_text = input("You: ")
        if user_text.lower() == "quit":
            break

        # Add what the user said to the history.
        messages.append({"role": "user", "content": user_text})

        # Send the full history to the model and get its answer.
        reply_text = get_reply(messages)

        # Add the model's answer to the history too.
        messages.append({"role": "assistant", "content": reply_text})

        print(f"Bot: {reply_text}\n")


if __name__ == "__main__":
    main()