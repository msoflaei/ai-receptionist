# Stage 5: Tools for the SMS agent. Bookings now need the customer to reply YES.

from dataclasses import dataclass

from langchain.tools import tool, ToolRuntime

from knowledge import search_knowledge


@dataclass
class CustomerContext:
    """Information our server knows about the customer. The model can't see or change it."""
    phone_number: str


# Bookings waiting for the customer to reply YES, keyed by phone number.
PENDING_BOOKINGS = {}


# Chunks scoring below this are treated as not relevant.
MIN_SCORE = 0.2

ORDERS = {
    "1001": {"status": "being prepared", "items": "1 large margherita"},
    "1002": {"status": "out for delivery", "items": "2 medium pepperoni"},
    "1003": {"status": "delivered", "items": "1 small veggie"},
}

BOOKINGS = []

@tool
def check_order_status(order_id: str) -> str:
    """Get the current status of a customer's order. Use this whenever a customer
    asks about an existing order. order_id is the order number, for example '1001'."""
    order = ORDERS.get(order_id)
    if order is None:
        return f"No order found with id {order_id}."
    return (
        f"Order {order_id} ({order['items']}) is {order['status']}. "
        "There is no estimated arrival time for this order, so do not give one."
    )


@tool
def book_table(name: str, day: str, time: str, people: int, runtime: ToolRuntime[CustomerContext]) -> str:
    """Prepare a table booking at the restaurant. Only use this when the customer has
    told you the name, day, time, and number of people. The booking is only saved
    after the customer replies YES."""
    # Never trust the model's arguments: check them before doing anything.
    missing = []
    if not name:
        missing.append("name")
    if not day:
        missing.append("day")
    if not time:
        missing.append("time")
    if not people or int(people) <= 0:
        missing.append("number of people")

    if missing:
        return "Booking NOT made. Missing information: " + ", ".join(missing) + ". Ask the customer for it."

    people = int(people)

        # Grounding check: the name must appear in something the customer actually typed.
    # This catches invented placeholder names like "John Doe" or "your name".
    customer_text = ""
    for message in runtime.state["messages"]:
        if message.type == "human":
            customer_text += " " + message.content.lower()

    if name.lower() not in customer_text:
        return (
            f"Booking NOT made. The customer never said the name '{name}'. "
            "Ask the customer for the name the booking should be under."
        )

    # The phone number comes from our server, not from the model.
    phone_number = runtime.context.phone_number
    PENDING_BOOKINGS[phone_number] = {"name": name, "day": day, "time": time, "people": people}

    return (
        f"Booking prepared but NOT saved yet: table for {people} under {name} on {day} at {time}. "
        "Tell the customer these details and ask them to reply YES to confirm."
    )

@tool
def search_faq(question: str) -> str:
    """Search Tony's Pizza information: hours, location, delivery, menu, prices,
    allergies, payment, and policies. Use this for general questions about the
    restaurant. Do NOT use this when the customer wants to book a table; for
    bookings, ask for any missing details and then use book_table.
    question is the customer's question in plain words."""
    results = search_knowledge(question, top_k=2)

    relevant_chunks = []
    for score, chunk in results:
        if score >= MIN_SCORE:
            relevant_chunks.append(chunk)

    if not relevant_chunks:
        return "No information found about this. Tell the customer you don't know, and offer to help with something else."

    return "\n\n".join(relevant_chunks)

# These two are NOT tools. Only our server code calls them, never the model.

def confirm_pending_booking(phone_number):
    """Save the customer's pending booking and return a confirmation message."""
    booking = PENDING_BOOKINGS.pop(phone_number)
    booking_id = len(BOOKINGS) + 1
    booking["id"] = booking_id
    booking["phone_number"] = phone_number
    BOOKINGS.append(booking)
    return (
        f"Confirmed! Table for {booking['people']} under {booking['name']} "
        f"on {booking['day']} at {booking['time']}. Booking number: {booking_id}."
    )


def cancel_pending_booking(phone_number):
    """Remove the customer's pending booking, if there is one."""
    PENDING_BOOKINGS.pop(phone_number, None)