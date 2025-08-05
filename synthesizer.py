from vocode.streaming.synthesizer.base_synthesizer import BaseSynthesizer

class CoquiSynthesizer(BaseSynthesizer):
    def __init__(self, tts_service):
        self.tts_service = tts_service

    async def synthesize(self, message: str, output_format="mp3") -> bytes:
        output_file = "agent_response.mp3"
        self.tts_service.generate_speech(message, output_file)
        with open(output_file, "rb") as f:
            return f.read()
