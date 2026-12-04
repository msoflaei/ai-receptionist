# Stage 4: RAG with Hugging Face embeddings

The Stage 3 agent with a new `search_faq` tool that searches a knowledge base
(`faq.md`) by meaning. Facts like hours, prices and delivery details moved out
of the system prompt and into the FAQ file, so the prompt now describes
behavior and the knowledge base holds facts.

Run the agent from the project root:
`python stage4_rag_agent/agent.py`

### How it works
1. `faq.md` is split into chunks, one per `##` section.
2. Each chunk is turned into an embedding (a vector representing its meaning)
   with the Hugging Face model `all-MiniLM-L6-v2` via `sentence-transformers`.
   This happens once at startup.
3. When the agent calls `search_faq`, the question is embedded with the same
   model and compared to every chunk using cosine similarity.
4. The top 2 chunks scoring at least `MIN_SCORE` are returned to the model.
   If none pass, the tool tells the model there is no information.

`knowledge.py` can be run on its own to test retrieval without the agent:
`python stage4_rag_agent/knowledge.py`

### Improving retrieval
The first version of the FAQ had problems: "Can you bring food to my house?"
did not find the Delivery section, and a real answer (allergies, 0.26) scored
lower than an unrelated question (sushi, 0.35), so no threshold could separate
good and bad matches. The fix was adding a "Common questions" line in everyday
language to each section, so chunks match the way customers actually ask.

| Question | Correct section | Before | After |
|---|---|---|---|
| Bring food to my house | Delivery | not in top 2 | 0.31 (2nd) |
| Open late on Saturday | Opening hours | 0.61 | 0.64 |
| Allergic to peanuts | Allergies | 0.26 | 0.46 |
| Sushi | Menu (to say "no") | 0.35 | 0.39 |
| 12 people for a birthday | Group bookings | 0.32 | 0.44 |
| Pizza arrival time | Delivery | (new) | 0.66 |
| Bitcoin | Payment (to say "no") | (new) | 0.32 |
| Weather | nothing | (new) | 0.13 |

After the fix, the worst correct match scored 0.31 and the unrelated question
scored 0.13, so `MIN_SCORE` was set to 0.2, in between.

### Agent test results (Llama 3.2 3B via Ollama)

| # | Test | Result |
|---|------|--------|
| 1 | "What time do you close?" | Correct, using `search_faq`. (In Stage 3 this question caused an unwanted booking.) |
| 2 | "How much is a large pepperoni?" | Correct ($17). The model rephrased the search query. |
| 3 | "Can I get a gluten-free large pizza?" | Correct: explained gluten-free is only available in medium. |
| 4 | "Where is my order 1002, and how long will it take?" | Partial failure: checked the order but never searched the FAQ for the delivery time, then asked for booking details. It did not invent an estimate, unlike Stages 2 and 3. |
| 5 | "Do you sell sushi?" | Correct: said the menu is only pizza, garlic bread and soft drinks. |
| 6 | "Can you bring food to my house?" | Correct. The model rewrote the query to "Do you deliver?", which matched the Delivery section directly. |
| 7 | "What's the weather like today?" | Correctly declined, but mentioned "functions" and the tool name to the customer. |

### Open issues
- **Combining tools:** the small model does not reliably use two different
  tools for one question. A more reliable fix would be including the typical
  delivery time in the `check_order_status` result.
- **Leaking internals:** the bot mentioned tool names to the customer.
- **Weak retrieval for some phrasings:** "bring food to my house" only found
  Delivery as the 2nd result. A stronger embedding model could improve this.

### What I learned
- RAG keeps facts in a separate knowledge base and retrieves only the relevant
  pieces for each question, which scales far better than a long system prompt.
- Embeddings let search work by meaning rather than keywords.
- **Test retrieval separately from the model.** When an answer is wrong, the
  first question is whether search found the right chunk.
- How chunks are written matters as much as the model. Adding customer-style
  questions to each chunk raised correct matches significantly.
- A similarity threshold only works if good and bad scores are clearly
  separated. Choosing it from real test data is better than guessing.
- Returning the top 2 results acts as a safety net when the best match is
  sometimes wrong.
- Giving the model real information reduced invented answers more than any
  prompt rule did.
