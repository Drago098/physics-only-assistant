
import os 
import requests 
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

OLLAMA_chat_url = "http://127.0.0.1:11434/api/chat"
API_KEY = os.getenv("AGENT_API_KEY", "") 

app = FastAPI()

class ChatRequest(BaseModel):
    messages: list
    model: str = "phi3:mini"
    temperature: float = 0.7
    stream:bool = False

@app.get("/health")
def health():
  return{"status ok" : True}


@app.post("/chat")
def chat(request: ChatRequest,x_api_key: str = Header(default="")):
  if API_KEY and x_api_key!=API_KEY:
    raise HTTPException(status_code=401, detail="Unauthorized")
  payload = {
      "model" : request.model,
      "messages" : request.messages,
      "stream" : request.stream,
      "options" : {"temperature" : request.temperature,
                   "num_predict": 128}
  }


  try:
        r = requests.post(OLLAMA_chat_url, json=payload, timeout=300)
        r.raise_for_status()
        return r.json()
  except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))