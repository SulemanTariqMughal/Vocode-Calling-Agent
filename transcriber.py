import whisper

# Load Whisper model once
model_whisper = whisper.load_model("base")

def transcription(audio, model=model_whisper):
    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio).to(model.device)

    try:
        _, probs = model.detect_language(mel)
        print(f"Detected language: {max(probs, key=probs.get)}")
    except Exception as e:
        print(f"Language detection failed: {e}")

    options = whisper.DecodingOptions(fp16=False)
    result = whisper.decode(model, mel, options)
    return (result.text or "").strip()
