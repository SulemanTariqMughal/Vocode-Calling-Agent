import requests

def query_gemma3_ollama(
    transcribed_text, model_name="gemma3:4b", ollama_url="http://localhost:11434"
):
    system_prompt = (
        "You are a helpful AI assistant making a phone call. "
        "Be concise, friendly, and professional. Keep responses under 50 words."
    )

    try:
        payload = {
            "model": model_name,
            "prompt": transcribed_text,
            "stream": False,
            "options": {"temperature": 0.7, "top_p": 0.9, "num_predict": 100},
            "system": system_prompt,
        }
        print(f"Querying {model_name} with: '{transcribed_text}'")
        response = requests.post(f"{ollama_url}/api/generate", json=payload, timeout=120)

        if response.status_code == 200:
            result = response.json()
            return (result.get("response", "")).strip()
        else:
            print(f"Ollama API error: {response.status_code} - {response.text}")
            return None

    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to Ollama. Make sure Ollama is running.")
        return None
