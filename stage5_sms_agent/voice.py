# Stage 5 (voice): Talk to the agent with your microphone and hear the reply.
# Pipeline: microphone -> Whisper (speech-to-text) -> agent -> macOS "say" (text-to-speech)

import subprocess
import time

import sounddevice as sd
from transformers import pipeline

from agent import handle_message

SAMPLE_RATE = 16000      # Whisper expects audio recorded at 16,000 samples per second
RECORD_SECONDS = 6       # How long each recording lasts
CALLER_ID = "+15145550099"  # A fake caller ID; on a real call this comes from the phone network

# Load the speech recognition model once at startup (downloaded from Hugging Face the first time).
print("Loading speech recognition model...")
speech_to_text = pipeline("automatic-speech-recognition", model="openai/whisper-base.en")

def record_audio():
    """Record from the microphone for RECORD_SECONDS and return the audio as an array of numbers."""
    print(f"  Listening for {RECORD_SECONDS} seconds... speak now.")
    audio = sd.rec(RECORD_SECONDS * SAMPLE_RATE, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()  # wait until the recording is finished
    return audio[:, 0]

def transcribe(audio):
    """Turn recorded audio into text using Whisper."""
    result = speech_to_text(
        {"raw": audio, "sampling_rate": SAMPLE_RATE},
        generate_kwargs={"max_new_tokens": 100},  # stop runaway output, like the dots on silence
    )
    text = result["text"].strip()

    # Whisper sometimes "hears" dots or symbols in silence. If there are no letters, treat it as silence.
    has_letters = False
    for character in text:
        if character.isalpha():
            has_letters = True
            break
    if not has_letters:
        return ""

    return text


def speak(text):
    """Read text aloud using the Mac's built-in "say" command."""
    subprocess.run(["say", text])

def main():
    print("\nTony's Pizza voice agent. Press Enter to talk, or type 'quit' to exit.\n")
    speak("Hi, thanks for calling Tony's Pizza. How can I help you?")

    while True:
        command = input("Press Enter to talk: ")
        if command.lower() == "quit":
            break

        audio = record_audio()

        # Measure how long each step takes. This is the silence a caller would hear.
        start = time.perf_counter()
        customer_text = transcribe(audio)
        after_speech_to_text = time.perf_counter()

        if not customer_text:
            print("  (I didn't hear anything)\n")
            continue

        print(f"You said: {customer_text}")

        reply_text = handle_message(CALLER_ID, customer_text, channel="voice")
        after_agent = time.perf_counter()

        print(f"Bot: {reply_text}")
        print(
            f"  [timing] speech-to-text: {after_speech_to_text - start:.1f}s, "
            f"agent: {after_agent - after_speech_to_text:.1f}s, "
            f"total: {after_agent - start:.1f}s\n"
        )

        speak(reply_text)


if __name__ == "__main__":
    main()