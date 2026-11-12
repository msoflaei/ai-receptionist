# Stage 2: An agent built from scratch. The model can call tools to look up
# orders and book tables, and we run the agent loop ourselves.

import json

from openai import OpenAI

from tools import TOOLS, run_tool

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

MODEL_NAME = "llama3.2"

SYSTEM_PROMPT = """You are the friendly receptionist at Tony's Pizza.
Opening hours: 11am to 10pm, every day.
Address: 123 Main Street.
Delivery: Yes, within 5 km, $3 fee.

You can check order status and book tables using your tools.
Never guess an order status. Always use the check_order_status tool.
Before booking a table, make sure you know the name, day, time, and number of people.
If something is missing, ask the customer for it.
Keep your answers short and polite.
Only share details that come from your tools or this prompt. Never invent times, prices, or estimates."""

# Safety limit: stop if the agent takes too many steps for one message.
MAX_STEPS = 5

def run_agent(messages):
    """Call the model repeatedly until it gives a final answer for the customer."""
    for step in range(MAX_STEPS):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOLS,
        )
        message = response.choices[0].message

        # If the model didn't ask for any tools, this is its final answer.
        if not message.tool_calls:
            messages.append({"role": "assistant", "content": message.content})
            return message.content



        # The model wants to use tools. First, save its request in the history,
        # so on the next call the model remembers what it asked for.
        tool_calls_for_history = []
        for tool_call in message.tool_calls:
            tool_calls_for_history.append({
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            })

        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": tool_calls_for_history,
        })

        # Run each tool the model asked for, and add each result to the history.
        for tool_call in message.tool_calls:
            tool_name = tool_call.function.name

            try:
                tool_arguments = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError:
                result = "Error: the tool arguments were not valid JSON."
            else:
                print(f"  [agent] calling {tool_name} with {tool_arguments}")
                result = run_tool(tool_name, tool_arguments)

            print(f"  [agent] result: {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

    # If we get here, the agent used all its steps without finishing.
    return "Sorry, I couldn't complete that. Could you try asking in a different way?"


def main():
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    print("Tony's Pizza agent. Type 'quit' to exit.\n")

    while True:
        user_text = input("You: ")
        if user_text.lower() == "quit":
            break

        messages.append({"role": "user", "content": user_text})

        # run_agent adds the tool calls and the final answer to the history itself.
        reply_text = run_agent(messages)

        print(f"Bot: {reply_text}\n")


if __name__ == "__main__":
    main()