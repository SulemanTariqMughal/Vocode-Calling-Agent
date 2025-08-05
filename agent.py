from vocode.streaming.agent.base_agent import BaseAgent

class GemmaAgent(BaseAgent):
    def __init__(self, model_name="gemma3:4b"):
        self.model_name = model_name

    async def respond(self, message: str, conversation_id: str):
        return query_gemma3_ollama(message, model_name=self.model_name)
