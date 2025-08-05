import whisper
import librosa
import requests
import os
import torch
import logging
import warnings
from TTS.api import TTS

model_whisper = whisper.load_model("base")

# Suppress all TTS-related logs
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
logging.getLogger('TTS').setLevel(logging.CRITICAL)
logging.getLogger('numba').setLevel(logging.CRITICAL)
logging.getLogger('trainer').setLevel(logging.CRITICAL)
logging.getLogger('matplotlib').setLevel(logging.CRITICAL)


class CoquiTTSService:
    def __init__(self, model_name="tts_models/en/ljspeech/fast_pitch", use_gpu=True):
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"

        try:
            print("Loading TTS model...")
            # Temporarily redirect stdout to suppress model loading messages
            import sys
            from io import StringIO
            
            old_stdout = sys.stdout
            sys.stdout = StringIO()
            
            self.tts_model = TTS(model_name=model_name).to(self.device)
            
            # Restore stdout
            sys.stdout = old_stdout
            
            print("Model loaded successfully")
        except Exception as e:
            # Ensure stdout is restored even if old_stdout wasn't set
            if 'old_stdout' in locals():
                sys.stdout = old_stdout
            print(f"Error loading Coqui TTS model: {e}")
            self.tts_model = None

    def generate_speech(self, text: str, output_filepath: str):

        if not self.tts_model:
            print("Coqui TTS model not initialized. Cannot generate speech.")
            return None

        print(f"Generating speech for: '{text[:50]}...' to {output_filepath}")
        try:
            self.tts_model.tts_to_file(text=text, file_path=output_filepath)
            print(f"Speech saved to: {output_filepath}")
            return output_filepath
        except Exception as e:
            print(f"Error generating speech with Coqui TTS: {e}")
            return None


def text_to_speech(text_to_convert: str, tts_service_instance: CoquiTTSService):

    if not tts_service_instance or tts_service_instance.tts_model is None:
        print("TTS service is not properly initialized. Cannot generate speech.")
        return None
    
    response_audio_filepath = "agent_response.mp3"
    
    generated_audio_path = tts_service_instance.generate_speech(text_to_convert, response_audio_filepath)
    
    if generated_audio_path:
        print(f"Agent's audio response saved to: {generated_audio_path}")
        return generated_audio_path
    else:
        print("Failed to generate agent's audio response.")
        return None
    

def transcription(audio, model1):

    model = model1
    audio = whisper.pad_or_trim(audio)

    mel = whisper.log_mel_spectrogram(audio).to(model.device)

    _, probs = model.detect_language(mel)
    print(f"Detected language: {max(probs, key=probs.get)}")

    options = whisper.DecodingOptions(fp16=False)
    result = whisper.decode(model, mel, options)
    # print(result.text)
    return result.text



def query_gemma3_ollama(transcribed_text, model_name="gemma3:4b", ollama_url="http://localhost:11434"):
    
    system_prompt = """You are a helpful AI assistant making a phone call. 
    Be concise, friendly, and professional. Keep responses under 50 words."""

    try:
        payload = {
            "model": model_name,
            "prompt": transcribed_text,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "top_p": 0.9,
                "num_predict": 100
            }
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        print(f"Querying {model_name} with: '{transcribed_text}'")
        response = requests.post(
            f"{ollama_url}/api/generate",
            json=payload,
            timeout=120
        )
        
        if response.status_code == 200:
            result = response.json()
            llm_response = result.get("response", "").strip()
            print(f"LLM Response: '{llm_response}'")
            return llm_response
        else:
            print(f"Ollama API error: {response.status_code} - {response.text}")
            return None
            
    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to Ollama. Make sure Ollama is running.")
        return None
    except Exception as e:
        print(f"Error querying Ollama: {e}")
        return None



if __name__ == "__main__":

    tts_service = CoquiTTSService(model_name="tts_models/en/ljspeech/fast_pitch", use_gpu=True)
    if tts_service.tts_model is None:
        print("TTS service could not be initialized. Exiting.")
        exit()

    audio, sr = librosa.load("qaudio.mp3", sr=16000)

    transcript = transcription(audio, model_whisper)
    LLM_response = query_gemma3_ollama(transcript)

    if LLM_response:
        generated_audio_path = text_to_speech(LLM_response, tts_service)
        
        if generated_audio_path:
            print(f"Full pipeline completed. Agent's response audio is at: {generated_audio_path}")
        else:
            print("TTS generation failed. Check previous logs.")
    else:
        print("LLM did not provide a response. Cannot proceed with TTS.")
