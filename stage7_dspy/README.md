# Stage 7: Intent router optimized with DSPy

An intent router, built and optimized with DSPy. It classifies each customer
message as `order_status`, `booking`, `restaurant_info` or `other`. This
addresses an open issue from Stage 5, where the agent confused what the
customer wanted (for example, sending "Book me a table for Friday" to the FAQ
search).

Run it from the project root:
`python stage7_dspy/router.py`

It prints every mistake and the final prompt DSPy built
(`dspy.inspect_history`).

### How DSPy works here
- **Signature** (`ClassifyIntent` in `router.py`): declares the input
  (`message`) and the output (`intent`, restricted to the four values), with
  no hand-written prompt. DSPy turns it into a prompt.
- **Metric** (`intent_is_correct`): an exact match between the predicted and
  labeled intent. The optimizer learns whatever the metric rewards.
- **Data** (`intent_data.json`): 40 hand-labeled messages, split into 20
  training and 20 dev examples. The optimizer only sees the training set; all
  accuracy numbers are measured on the dev set, so they reflect messages the
  optimizer never saw.
- **Optimizer** (`BootstrapFewShot`): runs the model on training examples,
  keeps the ones it gets right as demonstrations, adds labeled examples, and
  places them in the prompt. The optimized program is saved to
  `optimized_router.json`.

### Experiments (one change at a time)

| Version | Dev accuracy |
|---|---|
| Label names only, no examples (baseline) | 13/20 (65%) |
| + DSPy examples, training data in file order | 14/20 (70%) |
| + shuffled training data | 16/20 (80%) |
| + examples taken directly from labels (`max_labeled_demos=8`) | 16/20 (80%), different mistakes |
| Category descriptions, no examples (new baseline) | 18/20 (90%) |
| Category descriptions + DSPy examples | 19/20 (95%) |

What each step revealed:
- **Data order shaped the optimizer.** The data file was sorted by intent,
  and `BootstrapFewShot` stops once it has enough examples, so the first
  optimized prompt contained only order and booking examples. Shuffling the
  training data (with a fixed seed for reproducibility) fixed this.
- **Bootstrapping cannot teach the model's weakest category.** It only keeps
  examples the model already answers correctly. The model kept labeling
  restaurant questions as `other`, so no restaurant example made it into the
  prompt until labeled examples were allowed.
- **The same score can hide different behavior.** Two runs at 80% made
  different mistakes, which only reading the mistakes revealed.
- **Defining the task mattered most.** Describing what each category means
  raised the baseline from 65% to 90% with no examples. DSPy's examples then
  added 5 points.

### Remaining mistake
"Can you bring food to my house?" is classified as `other`: the same
paraphrase that was hard for embedding search in Stage 4. I did not add it
to the category descriptions, because tuning the prompt to fix a specific dev
example would make the dev set no longer an honest measure (overfitting to
the dev set).

### Practical notes
- DSPy caches model calls, so rerunning without changes reuses saved answers.
  This made the baseline a stable comparison point between experiments.
- The installed DSPy version required a non-empty `api_key` and the
  OpenAI-compatible address (`http://localhost:11434/v1`) for Ollama, unlike
  most online examples, which were written for older versions.
- A `try/except` that hid error details first made a configuration problem
  look like a 0% accurate model. Printing the error type made it obvious.

### What I learned
- DSPy separates **what** a step should do (signature, metric, data) from
  **how** the model is prompted, and optimizes the "how" automatically.
- An optimizer cannot compensate for an unclear task definition, but once the
  task is clear, it can still improve results.
- Measure on data the optimizer never saw, and do not tune to individual dev
  examples.
- Changing one thing at a time made it possible to attribute each
  improvement to a specific cause.
- Always inspect what the optimizer actually produced, not just the score.
