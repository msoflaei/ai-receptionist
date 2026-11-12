# Stage 3: The same tools as Stage 2, written with LangChain's @tool decorator.

from langchain.tools import tool
from knowledge import search_knowledge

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
    return f"Order {order_id} ({order['items']}) is {order['status']}."


@tool
def book_table(name: str, day: str, time: str, people: int) -> str:
    """Book a table at the restaurant. Only use this when you know the name,
    day, time, and number of people."""
    # Never trust the model's arguments: check them before saving anything.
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
    booking_id = len(BOOKINGS) + 1
    BOOKINGS.append({"id": booking_id, "name": name, "day": day, "time": time, "people": people})
    return f"Booked a table for {people} under {name} on {day} at {time}. Booking number: {booking_id}."

@tool
def search_faq(question: str) -> str:
    """Search Tony's Pizza information: hours, location, delivery, menu, prices,
    allergies, payment, and policies. Use this for any general question about
    the restaurant. question is the customer's question in plain words."""
    results = search_knowledge(question, top_k=2)

    relevant_chunks = []
    for score, chunk in results:
        if score >= MIN_SCORE:
            relevant_chunks.append(chunk)

    if not relevant_chunks:
        return "No information found about this. Tell the customer you don't know, and offer to help with something else."

    return "\n\n".join(relevant_chunks)