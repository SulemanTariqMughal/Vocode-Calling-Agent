import os
import torch
import numpy as np
import librosa
import soundfile as sf
from TTS.api import TTS

class CoquiTTSService:
    def __init__(self, model_name="tts_models/en/ljspeech/fast_pitch", use_gpu=True):
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        try:
            print("Loading TTS model...")
            self.tts_model = TTS(model_name=model_name).to(self.device)
            print("Model loaded successfully")
        except Exception as e:
            print(f"Error loading Coqui TTS model: {e}")
            self.tts_model = None

    def generate_speech(self, text: str, output_filepath: str):
        if not self.tts_model:
            print("Coqui TTS model not initialized.")
            return None

        if not output_filepath.lower().endswith(".wav"):
            output_filepath = output_filepath.rsplit(".", 1)[0] + ".wav"

        tmp_path = output_filepath + ".tmp.wav"
        try:
            # Generate raw audio
            self.tts_model.tts_to_file(text=text, file_path=tmp_path)

            # Load, normalize, and resample to 8kHz mono PCM16
            audio, sr = sf.read(tmp_path, always_2d=False)
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
                max_abs = np.max(np.abs(audio)) or 1.0
                audio = audio / max_abs
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            peak = float(np.max(np.abs(audio))) or 1.0
            target = 10 ** (-1.0 / 20.0)
            audio = (audio / peak) * target
            audio_8k = librosa.resample(y=audio, orig_sr=sr, target_sr=8000)
            sf.write(output_filepath, audio_8k, 8000, subtype="PCM_16")

            return output_filepath
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
