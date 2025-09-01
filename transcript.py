import librosa
from tts_service.py import CoquiTTSService
from transcriber import transcription, model_whisper
from llm_client import query_gemma3_ollama

def full_pipeline(input_audio_path: str):
    # Load input audio
    audio, _ = librosa.load(input_audio_path, sr=16000)

    # Step 1: Speech → Text
    transcript = transcription(audio, model_whisper)
    print(f"Transcript: {transcript}")

    # Step 2: LLM (text → response text)
    llm_response = query_gemma3_ollama(transcript)
    print(f"LLM Response: {llm_response}")

    # Step 3: Response text → Speech
    tts = CoquiTTSService()
    output_path = "agent_response.wav"
    tts.generate_speech(llm_response, output_path)

    return transcript, llm_response, output_path


if __name__ == "__main__":
    transcript, reply, audio_out = full_pipeline("qaudio.mp3")
    print(f"Final Reply: {reply}, saved at {audio_out}")
