# Fake "database" so we can test the agent without a real backend.
ORDERS = {
    "1001": {"status": "being prepared", "items": "1 large margherita"},
    "1002": {"status": "out for delivery", "items": "2 medium pepperoni"},
    "1003": {"status": "delivered", "items": "1 small veggie"},
}

# Table bookings get added here while the program runs.
BOOKINGS = []

def check_order_status(order_id):
    """Look up an order and return its status as text."""
    order = ORDERS.get(order_id)
    if order is None:
        return f"No order found with id {order_id}."
    return f"Order {order_id} ({order['items']}) is {order['status']}."


def book_table(name, day, time, people):
    """Save a table booking and return a confirmation as text."""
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

    people = int(people)  # the model sometimes sends a string like '4'
    booking_id = len(BOOKINGS) + 1
    BOOKINGS.append({"id": booking_id, "name": name, "day": day, "time": time, "people": people})
    return f"Booked a table for {people} under {name} on {day} at {time}. Booking number: {booking_id}."

# The model never sees our Python code. It only sees these descriptions,
# and uses them to decide when to call a tool and what arguments to pass.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_order_status",
            "description": "Get the current status of a customer's order. Use this whenever a customer asks about an existing order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order number, for example '1001'."},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_table",
            "description": "Book a table at the restaurant. Only use this when you know the name, day, time, and number of people.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Name for the booking."},
                    "day": {"type": "string", "description": "Day of the booking, for example 'Friday'."},
                    "time": {"type": "string", "description": "Time of the booking, for example '7pm'."},
                    "people": {"type": "integer", "description": "Number of people."},
                },
                "required": ["name", "day", "time", "people"],
            },
        },
    },
]

# Maps the tool name the model uses to the actual Python function.
AVAILABLE_TOOLS = {
    "check_order_status": check_order_status,
    "book_table": book_table,
}


def run_tool(name, arguments):
    """Find the Python function by name and call it with the model's arguments."""
    if name not in AVAILABLE_TOOLS:
        return f"Error: unknown tool '{name}'."

    tool_function = AVAILABLE_TOOLS[name]
    try:
        return tool_function(**arguments)
    except Exception as error:
        return f"Error while running {name}: {error}"