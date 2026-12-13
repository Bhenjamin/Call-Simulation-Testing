import time
from response_analysis import ResponseAnalysis 
from speech_to_text import SpeechTranscription
from text_to_speech import SpeechOutput 

# Speech to Text model used: https://github.com/SYSTRAN/faster-whisper
# STT_MODEL = "large-v3"
STT_MODEL = "small.en"

# Model used to generate caller response: https://ollama.com/library/qwen3:4b-instruct
RESP_MODEL = "qwen3:4b-instruct"

# Text to Speech model used: https://github.com/QwenLM/Qwen3-TTS
# TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

def main():
    print("Main starts")

    persona = ""
    print("+============================+")
    print("| ADR CALLER SIMULATION DEMO |")
    print("+============================+")
    print("(1) Priya")
    print("(2) Grace")
    print("(3) Marcus")
    print("(4) Hannah")
    persona = int(input("Please select a voice option: 1, 2, 3 or 4\n"))



    start_time = time.time()
    
    # Intialises the reponse analysis model
    analysis_model = ResponseAnalysis(RESP_MODEL, "persona1.txt")
    print("Analysis Model is loaded")

    # Initialises TTS model
    speech_recognition_model = SpeechTranscription(STT_MODEL)
    print("Speech Recognition Model is loaded")

    # Intialises STT model
    speech_model = SpeechOutput(TTS_MODEL, persona)
    print("Speech Model is loaded")

    end_time = time.time()
    print(f"Model load time: {end_time - start_time}")

    while(True):
        start_time = time.time()
        # Transcribe the user's response
        user_response = speech_recognition_model.transcribe_audio()
        end_time = time.time()
        print(f"Transcription Time: {end_time - start_time}")

        if(user_response == "Quit"):
            break

        # Create the caller's response
        start_time = time.time()
        ai_response = analysis_model.generate_response(user_response)
        end_time = time.time()
        print(f"Response Generation Time: {end_time - start_time}")

        # Generate and output the caller's reponse as audio 
        start_time = time.time()

        # Passes through response (0) and emotion (1)
        speech_model.generate_audio(ai_response[0], ai_response[1])
        end_time = time.time()
        print(f"Audio Generation Time: {end_time - start_time}")

if __name__ == "__main__":
    main() 