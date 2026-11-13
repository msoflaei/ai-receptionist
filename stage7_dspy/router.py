# Stage 7: An intent router built and optimized with DSPy.

import json
from pathlib import Path
from typing import Literal

import dspy
from dspy.teleprompt import BootstrapFewShot
import random

STAGE7_FOLDER = Path(__file__).parent
DATA_PATH = STAGE7_FOLDER / "intent_data.json"
OPTIMIZED_PATH = STAGE7_FOLDER / "optimized_router.json"

# Tell DSPy which model to use. "ollama_chat/" means "a chat model served by Ollama".
lm = dspy.LM("ollama_chat/llama3.2", api_base="http://localhost:11434/v1", api_key="ollama")
dspy.configure(lm=lm)


class ClassifyIntent(dspy.Signature):
    """Classify what a customer wants from a pizza restaurant."""

    message: str = dspy.InputField()
    intent: Literal["order_status", "booking", "restaurant_info", "other"] = dspy.OutputField(
        desc=(
            "order_status: questions about an existing order. "
            "booking: wanting to reserve a table. "
            "restaurant_info: questions about the restaurant, such as hours, holidays, location, "
            "parking, menu, prices, delivery, allergies, payment, or group sizes. "
            "other: anything unrelated to the restaurant, greetings, thanks, or asking for a person."
        )
    )

def load_examples(split):
    """Load the labeled messages for one split ("train" or "dev") as DSPy examples."""
    data = json.loads(DATA_PATH.read_text())
    examples = []
    for item in data:
        if item["split"] == split:
            example = dspy.Example(message=item["message"], intent=item["intent"]).with_inputs("message")
            examples.append(example)
    return examples


def intent_is_correct(example, prediction, trace=None):
    """The metric: is the predicted intent exactly the labeled one?"""
    return prediction.intent == example.intent

def measure_accuracy(program, examples, label):
    """Run the program on every example, print its mistakes, and return the accuracy."""
    correct = 0
    for example in examples:
        try:
            predicted_intent = program(message=example.message).intent
        except Exception as error:
            predicted_intent = f"(error: {type(error).__name__})"

        if predicted_intent == example.intent:
            correct += 1
        else:
            print(f"  wrong: '{example.message}' -> {predicted_intent} (expected {example.intent})")

    accuracy = correct / len(examples)
    print(f"{label}: {correct}/{len(examples)} correct ({accuracy:.0%})\n")
    return accuracy

def main():
    trainset = load_examples("train")
    # Shuffle so the optimizer meets all intents early, not just the first ones in the file.
    random.Random(42).shuffle(trainset)
    devset = load_examples("dev")
    print(f"\n{len(trainset)} training examples, {len(devset)} dev examples.\n")

    # 1. Baseline: the signature alone, with no examples in the prompt.
    baseline = dspy.Predict(ClassifyIntent)
    print("Baseline (no examples):")
    measure_accuracy(baseline, devset, "Baseline on dev set")

    # 2. Optimize: DSPy picks training examples to include in the prompt.
    optimizer = BootstrapFewShot(metric=intent_is_correct, max_bootstrapped_demos=4, max_labeled_demos=8)
    optimized = optimizer.compile(dspy.Predict(ClassifyIntent), trainset=trainset)

    # 3. Measure the optimized version on the same dev set.
    print("Optimized (examples chosen by DSPy):")
    measure_accuracy(optimized, devset, "Optimized on dev set")

    # 4. Save the optimized program and show the prompt DSPy built.
    optimized.save(str(OPTIMIZED_PATH))
    print(f"Saved optimized program to {OPTIMIZED_PATH}\n")
    print("This is the last prompt the optimized program sent to the model:")
    dspy.inspect_history(n=1)


if __name__ == "__main__":
    main()

