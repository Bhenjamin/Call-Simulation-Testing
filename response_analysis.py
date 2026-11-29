import time
import re
from ollama import chat
from ollama import ChatResponse

MAX_TOKENS = 50 # can use up to 32768 per message  

class ResponseAnalysis:
    def __init__(self, model_name: str, persona_file: str):
        self.model = model_name;

        # Instructions for AI - read from a file
        with open(f"./personas/{persona_file}") as file:
            self.system_instructions = file.read()

        # Add the initial system prompt (persona of the caller)
        # History stores the entire conversation for the AI to review each time
        # a new message is generated 

        self.history = [{"role": "system", "content": self.system_instructions}]

    # Classifies each AI response with an output
    @staticmethod
    def createResponse(role: str, content: str, emotion: str)->dict:
        return {
            "role": role, 
            "content": content,
            "emotion": emotion
        }

    def generate_response(self, user_input)->list[str]:

        # Conversation context - Add the users' response to conversation history
        self.history.append({"role": "user", "content": user_input})

        response: ChatResponse = chat(
            model=self.model,
            messages=self.history,
            think=False,
            options={"num_predict": MAX_TOKENS},
            keep_alive="10m"
        )

        ai_response = response.message.content or ""

        if(ai_response == ""):
           raise ValueError("AI generated no response") 
        
        # Splits into a list of emotion and text
        split_list = re.split("[()]", ai_response)[1:]
        
        # Update the conversation history
        self.history.append(self.createResponse("assistant", split_list[1], split_list[0]))

        return split_list