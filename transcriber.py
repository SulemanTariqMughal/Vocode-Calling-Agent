from vocode.streaming.transcriber.base_transcriber import BaseTranscriber
import numpy as np

class WhisperTranscriber(BaseTranscriber):
    def __init__(self, model):
        self.model = model

    async def transcribe(self, chunk):
        # Convert audio chunk to numpy array (mono)
        audio_data = np.frombuffer(chunk, np.int16).astype(np.float32) / 32768.0
        text = transcription(audio_data, self.model)
        return text
