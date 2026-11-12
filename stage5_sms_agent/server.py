# Stage 5: A web server that receives SMS messages from Twilio and replies using the agent.

from fastapi import FastAPI, Form
from fastapi.responses import Response
from twilio.twiml.messaging_response import MessagingResponse

from agent import handle_message

app = FastAPI()


@app.get("/")
def health_check():
    """A simple page to check that the server is running."""
    return {"status": "ok"}


@app.post("/sms")
def receive_sms(From: str = Form(...), Body: str = Form(...)):
    """Twilio calls this URL every time someone texts our Twilio number."""
    print(f"\nSMS from {From}: {Body}")

    reply_text = handle_message(From, Body)
    print(f"Reply: {reply_text}")

    # Twilio expects the reply in its XML format, called TwiML.
    twiml = MessagingResponse()
    twiml.message(reply_text)
    return Response(content=str(twiml), media_type="application/xml")