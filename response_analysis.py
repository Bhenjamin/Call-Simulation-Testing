import time
import re
import json
from ollama import chat
from pydantic import BaseModel
from ollama import ChatResponse

MAX_TOKENS = 50 # can use up to 32768 per message  


class Response(BaseModel):
    role: str # Whos saying it 
    content: str # Message
    emotion: str | None # Emotional classification of the message at the moment only AI responses have emotional classification


class ResponseAnalysis:
    def __init__(self, model_name: str, persona_file: str):
        self.model = model_name

        # Instructions for AI - read from a file
        with open(f"./personas/{persona_file}") as file:
            self.system_instructions = file.read()

        # Add the initial system prompt (persona and instructions for the AI caller)
        # History stores the entire conversation for the AI to review each time
        # a new message is generated 

        """
        self.history - a list of dictionaries containing the conversation information
        """
        self.history = [{
            "role": "system",
            "content": self.system_instructions,
            "emotion": None
        }]

    def generate_response(self, user_input)->list[str]:

        self.history.append({
            "role": "user",
            "content": user_input,
            "emotion": "n"
        })

        response: ChatResponse = chat(
            model=self.model,
            messages=self.history,
            format=Response.model_json_schema(),
            think=False,
            options={"num_predict": MAX_TOKENS},
            keep_alive="10m"
        )

        ai_response = response.message.content or ""

        if(ai_response == ""):
           raise ValueError("AI generated no response") 

        print(ai_response) 

        # Convert from JSON String to Dictionary
        dict_resp = json.loads(ai_response)

        # Debugging
        print(dict_resp)

        # Update the conversation history
        self.history.append(dict_resp)

        print(self.history)

        return [dict_resp["content"], dict_resp["emotion"]]