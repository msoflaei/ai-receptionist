# Stage 5: SMS and voice agent

The Stage 4 agent connected to the channels customers use: a web server that
receives SMS messages through a Twilio-compatible webhook, and a local voice
interface. Both share the same `handle_message` function in `agent.py`, so all
safety checks apply to both channels.

### How the SMS server works
1. Twilio sends each incoming SMS to the `/sms` endpoint (FastAPI, in
   `server.py`) as form data with `From` (the sender's number) and `Body`
   (the message).
2. `handle_message` first checks whether the customer has a pending booking.
   "YES" confirms it and "NO" cancels it, both handled in code without the model.
3. Any other message goes to the agent, with the phone number as the
   `thread_id`, so each customer has separate memory.
4. The reply is returned as TwiML, the XML format Twilio expects.

Start the server from this folder:
```
cd stage5_sms_agent
uvicorn server:app --port 8000
```

The webhook was tested by simulating Twilio's requests with curl, from a
second terminal:
```
curl -X POST http://localhost:8000/sms \
  --data-urlencode "From=+15145550001" \
  --data-urlencode "Body=What time do you close?"
```

`agent.py` can also be run on its own to chat in the terminal as a test phone
number: `python stage5_sms_agent/agent.py`

### Safety design: confirmation and grounding
- **Bookings need a YES, checked in code.** `book_table` no longer saves
  anything; it creates a pending booking. Only a reply of "YES" saves it, and
  this check runs before the model is involved, so the model cannot skip it.
  This fixes the Stage 3 bug where the agent made a booking from an unrelated
  question.
- **The confirmation message is written by code.** The model first wrote
  "Table booked... reply YES to confirm", which contradicts itself. Now the
  code builds the message from the exact data that will be saved.
- **Hidden customer context.** The phone number reaches the tools through
  LangChain's `ToolRuntime` context, which the model cannot see or change, so
  it cannot put a booking under another customer's number.
- **Grounding check on the name.** When a new number sent only "YES", the
  model invented a whole booking for "John Doe" on Friday at 20:00. The
  confirmation step stopped it from being saved, but a customer could reply
  YES without reading. `book_table` now checks that the name appears in
  something the customer actually typed. Only the name is checked, because
  days and times are often reformatted legitimately ("8pm" becomes "20:00").

### SMS test results (Llama 3.2 3B via Ollama)
| Test | Result |
|------|--------|
| Booking with all details, then YES | Confirmed in code, without calling the model. |
| YES from a different number | Not confirmed: each number has its own pending bookings and memory. |
| YES from a brand-new number | Model tried to invent a booking ("John Doe"); after adding the grounding check, no booking was prepared. |
| Booking with missing details over several messages | Validation caught missing fields, and the booking completed once all details were given. |
| Reply "no" to a pending booking | Cancelled in code with a clear message (originally the "no" went to the model and produced a confusing reply about delivery). |
| "What time do you close?" | Answered from the FAQ, with no unwanted booking. |

### Voice agent

`voice.py` adds a local voice interface using the same `handle_message`
function as the SMS server:

microphone → Whisper (`openai/whisper-base.en` via Hugging Face `transformers`)
→ agent → macOS `say` (text-to-speech)

Run it from the project root: `python stage5_sms_agent/voice.py`. Each turn
records 6 seconds from the microphone. `handle_message` takes a `channel`
argument so the confirmation is worded "Say yes to confirm" on voice, and
punctuation is stripped so Whisper's "Yes." counts as a confirmation.

#### Latency (on a MacBook Air, Llama 3.2 3B via Ollama)
| Step | Typical time |
|------|--------------|
| Speech-to-text (Whisper) | 1–2 s (5.8 s on the first call while warming up) |
| Agent | 10–14 s |
| "Yes" confirmation (handled in code, no model call) | 0.0 s |

The agent is the bottleneck: each tool-using question needs two model calls,
each processing the system prompt, tool descriptions and FAQ chunks. Real
voice agents aim for about one second. Ways to reduce latency include faster
hosted models, shorter prompts and tool results, streaming the reply,
filler phrases while tools run, voice activity detection instead of
fixed-length recordings, and handling common requests in code.

#### Voice test results
| Test | Result |
|------|--------|
| "What time do you close?" | Correct. |
| "How much is a large pepperoni?" | Correct price, but listed all sizes instead of only the large. |
| Booking over two spoken turns, then "Yes." | Worked: the agent remembered details from the first turn, and the "Yes." was confirmed in code. |
| "Can you bring food to my home?" | Correct; the model rewrote the query to "Do you deliver?". |
| Silence | **Bug:** Whisper hallucinated hundreds of dots (taking 27 s), and the agent treated them as a message and re-answered the previous question. Total delay: 46 s. |

#### Fixes
- Limited Whisper's output with `max_new_tokens` to stop runaway generation.
- Transcripts with no letters are treated as silence and never reach the agent.
  Result: silence now shows "I didn't hear anything" and nothing is sent to
  the agent, instead of the previous 46-second delay and repeated answer.
  Normal speech still works with the filter.

### Open issues
- **Wrong tool for bookings:** "Book me a table for Friday" often goes to
  `search_faq` first, even after clarifying the tool descriptions.
- **Forgetting details:** the model sometimes drops details the customer gave
  in an earlier message (for example, the day).
- **Memory mismatch:** when code replaces or handles a reply (the confirmation
  message, YES and NO), the agent's memory does not record it, so what the
  agent remembers can differ from what the customer saw.
- **Awkward replies to messages with no context,** such as a lone "YES" from
  a new number.
- **Small formatting issues:** a double period in "8 p.m..", and answers that
  include more information than asked.

### Limitations
- **Latency:** each agent turn takes 10–14 seconds with a local 3B model on a
  laptop. This is acceptable for SMS but far too slow for a phone call, where
  replies should come in about one second.
- **Not tested with a live phone number:** the webhook was tested by
  simulating Twilio's requests with curl. A live deployment would also need
  replies within Twilio's webhook timeout (about 15 seconds), which slow agent
  turns come close to. In production, the usual solution is to reply to
  Twilio immediately and send the agent's answer afterwards through Twilio's
  API.

### What I learned
- A webhook turns the agent into a service that other systems can call.
- Keeping the agent separate from the channel let SMS and voice share all the
  same logic and safety checks.
- Each channel needs its own rules: SMS replies must be short and plain text,
  and voice needs different wording and messier input handling.
- Any action with real consequences should be confirmed by the customer, and
  that confirmation must be checked in code, not by the model.
- Information the model must not control (like who the customer is) should
  come from the server through hidden context.
- Grounding checks catch values the model invents, but they must be designed
  carefully so they do not reject legitimate inputs.
- Latency matters far more on voice than on SMS, and measuring each step
  showed the model calls are the bottleneck. The fastest model call is the one
  you don't make.
- Speech recognition can produce text from silence or noise, so input must be
  validated before it reaches the agent, just as the agent's output is
  validated before it reaches the database.
- Testing each layer separately (agent in the terminal, then the server with
  curl, then voice) made it easy to find where each problem came from.
