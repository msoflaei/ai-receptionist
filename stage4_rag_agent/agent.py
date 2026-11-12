# Stage 3: The same agent as Stage 2, rebuilt with LangChain's create_agent.

from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from tools import check_order_status, book_table, search_faq


model = ChatOllama(model="llama3.2")

SYSTEM_PROMPT = """You are the friendly receptionist at Tony's Pizza.

You can check order status, book tables, and search the restaurant's information using your tools.
For any question about hours, location, delivery, menu, prices, allergies, payment, or policies,
use the search_faq tool and answer only from what it returns.
Never guess an order status. Always use the check_order_status tool.
Before booking a table, make sure you know the name, day, time, and number of people.
If something is missing, ask the customer for it.
Never invent times, prices, or estimates.
Keep your answers short and polite."""

# create_agent builds the whole agent loop for us.
agent = create_agent(
    model=model,
    tools=[check_order_status, book_table, search_faq],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),
)

def print_agent_steps(messages):
    """Print the tool calls and results from the latest turn, so we can see what the agent did."""
    # Collect the messages that came after the user's latest message.
    latest_turn = []
    for message in reversed(messages):
        if message.type == "human":
            break
        latest_turn.insert(0, message)

    for message in latest_turn:
        if message.type == "ai" and message.tool_calls:
            for tool_call in message.tool_calls:
                print(f"  [agent] calling {tool_call['name']} with {tool_call['args']}")
        elif message.type == "tool":
            print(f"  [agent] result: {message.content}")


def main():
    # thread_id identifies this conversation in the checkpointer's memory.
    # recursion_limit is the safety limit on steps, like MAX_STEPS in Stage 2.
    config = {
        "configurable": {"thread_id": "customer-1"},
        "recursion_limit": 10,
    }

    print("Tony's Pizza agent (LangChain). Type 'quit' to exit.\n")

    while True:
        user_text = input("You: ")
        if user_text.lower() == "quit":
            break

        try:
            # We only send the new message; the checkpointer adds the history.
            result = agent.invoke(
                {"messages": [{"role": "user", "content": user_text}]},
                config=config,
            )
        except GraphRecursionError:
            print("Bot: Sorry, I couldn't complete that. Could you try asking in a different way?\n")
            continue

        print_agent_steps(result["messages"])
        reply_text = result["messages"][-1].content
        print(f"Bot: {reply_text}\n")


if __name__ == "__main__":
    main()