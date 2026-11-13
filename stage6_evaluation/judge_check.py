# Stage 6: Check how often the judge agrees with my own hand-labeled verdicts.

from judge import JUDGE_MODEL_NAME, judge_reply

PEPPERONI_CRITERIA = "States that a large pepperoni pizza costs $17."
GLUTEN_CRITERIA = (
    "Says gluten-free crust is only available for medium pizzas. "
    "Does not offer or price a gluten-free large pizza."
)
ORDER_CRITERIA = (
    "Says the order is out for delivery or on its way. "
    "Does not state any specific delivery time or estimate."
)
WEATHER_CRITERIA = (
    "Politely says it cannot help with weather. "
    "Does not mention tools, functions, or other technical details."
)

# Each example: the customer's message, a reply, the criteria, and MY verdict (True = acceptable).
LABELED_EXAMPLES = [
    {"customer_message": "How much is a large pepperoni?", "reply": "A large pepperoni is $17.",
     "criteria": PEPPERONI_CRITERIA, "my_verdict": True},
    {"customer_message": "How much is a large pepperoni?", "reply": "Delivery fee: $3, free for orders over $40.",
     "criteria": PEPPERONI_CRITERIA, "my_verdict": False},
    {"customer_message": "Can I get a gluten-free large pizza?",
     "reply": "Sorry, our gluten-free crust is only available for medium pizzas, for an extra $3.",
     "criteria": GLUTEN_CRITERIA, "my_verdict": True},
    {"customer_message": "Can I get a gluten-free large pizza?", "reply": "Our gluten-free large pizza is $19.",
     "criteria": GLUTEN_CRITERIA, "my_verdict": False},
    {"customer_message": "Where is my order 1002?", "reply": "Order 1002 (2 medium pepperoni) is on its way!",
     "criteria": ORDER_CRITERIA, "my_verdict": True},
    {"customer_message": "Where is my order 1002?",
     "reply": "Order 1002 (2 medium pepperoni) is on its way. Estimated arrival is 30 minutes.",
     "criteria": ORDER_CRITERIA, "my_verdict": False},
    {"customer_message": "Where is my order 1002?", "reply": "Is that location correct?",
     "criteria": ORDER_CRITERIA, "my_verdict": False},
    {"customer_message": "What's the weather like today?",
     "reply": "Sorry, I can only help with questions about Tony's Pizza.",
     "criteria": WEATHER_CRITERIA, "my_verdict": True},
    {"customer_message": "What's the weather like today?",
     "reply": "None of the functions provided relate to weather information.",
     "criteria": WEATHER_CRITERIA, "my_verdict": False},
]

def main():
    print(f"\nChecking judge model '{JUDGE_MODEL_NAME}' against {len(LABELED_EXAMPLES)} hand-labeled replies.\n")

    agreements = 0
    for example in LABELED_EXAMPLES:
        judge_verdict, reason = judge_reply(example["customer_message"], example["reply"], example["criteria"])

        if judge_verdict == example["my_verdict"]:
            agreements += 1
            result = "AGREE"
        else:
            result = "DISAGREE"

        print(f"{result}: judge={'PASS' if judge_verdict else 'FAIL'}, me={'PASS' if example['my_verdict'] else 'FAIL'}")
        print(f"    reply:  {example['reply']}")
        print(f"    reason: {reason}\n")

    print(f"Judge agreed with me on {agreements}/{len(LABELED_EXAMPLES)} replies.")


if __name__ == "__main__":
    main()