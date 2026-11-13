# Stage 5: The agent as a function the SMS server can call, one conversation per phone number.

from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from tools import (
    CustomerContext,
    PENDING_BOOKINGS,
    book_table,
    cancel_pending_booking,
    check_order_status,
    confirm_pending_booking,
    search_faq,
)

model = ChatOllama(model="llama3.2")

SYSTEM_PROMPT = """You are the friendly receptionist at Tony's Pizza, replying to customers by text message or phone call.

You can check order status, book tables, and search the restaurant's information using your tools.
For any question about hours, location, delivery, menu, prices, allergies, payment, or policies,
use the search_faq tool and answer only from what it returns.
Never guess an order status. Always use the check_order_status tool.
Before booking a table, make sure you know the name, day, time, and number of people.
If something is missing, ask the customer for it.
When a booking is prepared, repeat the details and ask the customer to reply YES to confirm.
Never invent times, prices, or estimates.
Never mention your tools or functions to the customer.
Keep replies short (under 320 characters) and in plain text, with no markdown or lists."""

agent = create_agent(
    model=model,
    tools=[check_order_status, book_table, search_faq],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=InMemorySaver(),
    context_schema=CustomerContext,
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


def handle_message(phone_number, text, channel="sms"):
    """Handle one incoming message from a customer and return the reply text.
    channel is "sms" or "voice", and only changes how the confirmation is worded."""
    # Step 1: Replies to a pending booking are handled here in code, before the model.
    if phone_number in PENDING_BOOKINGS:
        # Remove punctuation at the ends, so "Yes." from speech recognition also counts.
        answer = text.strip().upper().strip(".!?,")
        if answer == "YES":
            return confirm_pending_booking(phone_number)

        # Anything other than YES cancels the pending booking.
        cancel_pending_booking(phone_number)

        # A plain "no" gets a clear reply from code, without involving the model.
        if answer == "NO":
            return "No problem, I've cancelled that booking. Is there anything else I can help with?"

    # Step 2: Everything else goes to the agent, with this customer's own memory.
    config = {
        "configurable": {"thread_id": phone_number},
        "recursion_limit": 10,
    }

    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": text}]},
            config=config,
            context=CustomerContext(phone_number=phone_number),
        )
    except GraphRecursionError:
        return "Sorry, I couldn't complete that. Could you try asking in a different way?"

    print_agent_steps(result["messages"])

    # Remove stray quotation marks the model sometimes adds around its reply.
    reply_text = result["messages"][-1].content.strip().strip('"')

    # If the agent just prepared a booking, our code writes the confirmation
    # question itself, so the wording is always clear and correct.
    if phone_number in PENDING_BOOKINGS:
        booking = PENDING_BOOKINGS[phone_number]
        if channel == "voice":
            confirm_instruction = "Say yes to confirm."
        else:
            confirm_instruction = "Reply YES to confirm."
        reply_text = (
            f"Please confirm: table for {booking['people']} under {booking['name']} "
            f"on {booking['day']} at {booking['time']}. {confirm_instruction}"
        )

    return reply_text


# Run this file directly to chat in the terminal as a fake phone number.
if __name__ == "__main__":
    test_phone_number = "+15145550001"
    print(f"Testing as {test_phone_number}. Type 'quit' to exit.\n")
    while True:
        user_text = input("You: ")
        if user_text.lower() == "quit":
            break
        print(f"Bot: {handle_message(test_phone_number, user_text)}\n")