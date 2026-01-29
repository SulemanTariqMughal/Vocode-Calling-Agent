Vocode Calling Agent is a Python project that automates voice calls using speech synthesis and transcription. It is designed to:

- Synthesize speech from text for outbound calls
- Transcribe incoming audio in real time
- Store and manage call transcripts

The project is modular, allowing you to extend or replace the speech synthesis and transcription components. It is suitable for building conversational AI agents, automated customer service, or telephony bots.

**Main Components:**
- `agent.py`: Orchestrates the calling workflow
- `synthesizer.py`: Converts text to speech
- `transcriber.py`: Converts speech to text
- `transcript.py`: Handles transcript storage and management

To get started, install the dependencies from `requirements.txt` and run `agent.py`.