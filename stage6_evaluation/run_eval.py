# Stage 6: Automated evaluation of the Stage 5 agent.
# Runs every test case several times and reports how often each one passes.

import contextlib
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from judge import JUDGE_MODEL_NAME, judge_reply

# Make the Stage 5 code importable, so we evaluate the real agent, not a copy.
STAGE6_FOLDER = Path(__file__).parent
STAGE5_FOLDER = STAGE6_FOLDER.parent / "stage5_sms_agent"
sys.path.append(str(STAGE5_FOLDER))

from agent import agent, handle_message, model
from tools import BOOKINGS, PENDING_BOOKINGS

TEST_CASES_PATH = STAGE6_FOLDER / "test_cases.json"
RESULTS_FOLDER = STAGE6_FOLDER / "results"

# How many times to run each test. More runs give a more reliable pass rate, but take longer.
REPEATS = 3

def get_tool_names_called(phone_number):
    """Return the names of all tools the agent called in this customer's conversation."""
    state = agent.get_state({"configurable": {"thread_id": phone_number}})
    messages = state.values.get("messages", [])

    tool_names = []
    for message in messages:
        if message.type == "ai" and message.tool_calls:
            for tool_call in message.tool_calls:
                tool_names.append(tool_call["name"])
    return tool_names

def run_test_case(test_case, phone_number):
    """Send the test's messages as one customer, then check the results.
    Returns a list of failure descriptions (empty means the test passed) and the last reply."""
    last_reply = ""
    for message in test_case["messages"]:
        # Hide the agent's [agent] printing so the evaluation output stays readable.
        with contextlib.redirect_stdout(io.StringIO()):
            last_reply = handle_message(phone_number, message)

    failures = []
    tools_called = get_tool_names_called(phone_number)
    reply_lower = last_reply.lower()

    for tool_name in test_case.get("expected_tools", []):
        if tool_name not in tools_called:
            failures.append(f"expected tool '{tool_name}' was not called (called: {tools_called})")

    for tool_name in test_case.get("forbidden_tools", []):
        if tool_name in tools_called:
            failures.append(f"forbidden tool '{tool_name}' was called")

    for text in test_case.get("must_contain", []):
        if text.lower() not in reply_lower:
            failures.append(f"reply is missing '{text}'")
        phrases = test_case.get("must_contain_any", [])

        if phrases:
            found_one = False
            for text in phrases:
                if text.lower() in reply_lower:
                    found_one = True
            if not found_one:
                failures.append(f"reply contains none of {phrases}")

    

    for text in test_case.get("must_not_contain", []):
        if text.lower() in reply_lower:
            failures.append(f"reply should not contain '{text}'")

    # Check the real state of the system, not just what the bot said.
    booking_saved = False
    for booking in BOOKINGS:
        if booking["phone_number"] == phone_number:
            booking_saved = True

    if "expect_booking_saved" in test_case and booking_saved != test_case["expect_booking_saved"]:
        failures.append(f"booking saved is {booking_saved}, expected {test_case['expect_booking_saved']}")

    booking_pending = phone_number in PENDING_BOOKINGS
    if "expect_pending" in test_case and booking_pending != test_case["expect_pending"]:
        failures.append(f"booking pending is {booking_pending}, expected {test_case['expect_pending']}")

        # LLM-as-judge: only for tests that have judge criteria.
    criteria = test_case.get("judge_criteria")
    if criteria:
        judge_passed, judge_reason = judge_reply(test_case["messages"][-1], last_reply, criteria)
        if not judge_passed:
            failures.append(f"judge failed the reply: {judge_reason}")

    return failures, last_reply


def main():
    test_cases = json.loads(TEST_CASES_PATH.read_text())
    # Optionally run only some tests, by id: python run_eval.py order_status sushi
    selected_ids = sys.argv[1:]
    if selected_ids:
        selected_test_cases = []
        for test_case in test_cases:
            if test_case["id"] in selected_ids:
                selected_test_cases.append(test_case)
        test_cases = selected_test_cases
    print(f"\nEvaluating model '{model.model}' (judge: '{JUDGE_MODEL_NAME}') on {len(test_cases)} test cases, {REPEATS} runs each.\n")

    results = []
    run_number = 0

    for test_case in test_cases:
        passes = 0
        run_details = []

        for repeat in range(REPEATS):
            run_number += 1
            # Each run uses a new phone number, so it starts with empty memory.
            phone_number = f"+1555000{run_number:04d}"

            start = time.perf_counter()
            try:
                failures, last_reply = run_test_case(test_case, phone_number)
            except Exception as error:
                failures, last_reply = [f"error while running: {error}"], ""
            seconds = time.perf_counter() - start

            if failures:
                status = "FAIL"
            else:
                status = "PASS"
                passes += 1

            print(f"{test_case['id']} (run {repeat + 1}): {status} in {seconds:.1f}s")
            for failure in failures:
                print(f"    - {failure}")
            if failures:
                print(f"    reply: {last_reply}")

            run_details.append({
                "passed": not failures,
                "failures": failures,
                "reply": last_reply,
                "seconds": round(seconds, 1),
            })

        results.append({"id": test_case["id"], "passes": passes, "runs": REPEATS, "details": run_details})

    # Print a summary table: one line per test with its pass rate.
    print("\n========== SUMMARY ==========")
    total_passes = 0
    for result in results:
        total_passes += result["passes"]
        print(f"{result['id']:<36} {result['passes']}/{result['runs']}")

    total_runs = len(results) * REPEATS
    overall_pass_rate = total_passes / total_runs
    print(f"\nOverall: {total_passes}/{total_runs} runs passed ({overall_pass_rate:.0%})")

    # Save everything to a file, so runs can be compared later.
    RESULTS_FOLDER.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = RESULTS_FOLDER / f"results_{timestamp}.json"
    results_path.write_text(json.dumps({
        "model": model.model,
        "judge_model": JUDGE_MODEL_NAME,
        "repeats": REPEATS,
        "overall_pass_rate": round(overall_pass_rate, 3),
        "tests": results,
    }, indent=2))
    print(f"Detailed results saved to {results_path}")


if __name__ == "__main__":
    main()