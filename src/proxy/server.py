from os import environ
import re
from sympy.printing.numpy import func
from operator import le, ge
from sympy import false
from sympy.logic import inference
from sympy.physics.units import me, temperature
from xxlimited import Str
from typing import List, Any
from accelerate.commands.menu.keymap import i
from fsspec import asyn
from pyexpat import model as md
from fastapi import FastAPI,HTTPException,status
from pydantic import BaseModel,Field
from enum import StrEnum
from typing import Annotated,Literal
import yaml
from pathlib import Path
from models.mmbert import MMBertBackbone
from preprocessor.normalizer import PreTokenizerNormalizer
from proxy.ring_buffer import OutputRingBuffer
from inference import GlaDosPipeline
import asyncio
from openai import AsyncOpenAI


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODELS_CONFIG = PROJECT_ROOT / "configs" / "models.yaml"
FALLBACK_MODELS_CONFIG = PROJECT_ROOT / "configs" / "model.yaml"

with open(DEFAULT_MODELS_CONFIG,"r") as file:
    raw_models = yaml.safe_load(file)
#gemini api
gemini_client = AsyncOpenAI(
    api_key=environ["GEMINI_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
#get active models
active_model = {}
for items in raw_models["models"]:
    if items["enabled"] == True:
        active_model.update({items["name"]:items["id"]})

models = StrEnum("models",active_model)

#regex
model_split = re.compile(r"/")

#start the model from checkpoints
pipe = GlaDosPipeline()

class message(BaseModel):
    role: Literal["system","developer","user",'assistant',"tool"]
    content: str | None

class function(BaseModel):
    name: str
    description: str | None
    parameters:Any | None = None
    strict: bool | None = None

class tool(BaseModel):
    type: Literal["function"] = "function"
    function: function

class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[message] = []
    stream: bool = False
    temperature: Annotated[float,Field(ge=0),Field(le=2)] = 1.0
    max_token: int | None = None
    tools: list[tool] | None = None
    tool_choice: str | None = None
    resoning_effort: str | None = None

app = FastAPI(title="GlaDos Guardrail")

@app.get("/v1/models")
def model_info():
    return active_model

@app.post("/v1/chat/completions")
async def get_response(request: ChatCompletionRequest):
    user_messages = [
        msg.content for msg in request.messages
        if msg.role == "user" and msg.content
    ]

    if not user_messages:
        raise HTTPException(status_code=400, detail="No user messages found to inspect.")

    is_unsafe = False
    redacted_texts = []
    detected_model_id = None

    for prompt in user_messages:
        output = await asyncio.to_thread(pipe.inspect, prompt)
        res = output.to_dict()
        # print(res)

        if res.get("is_unsafe"):
            is_unsafe = True

        redacted_texts.append(res["redacted_prompt"])
        detected_model_id = res["route_decision"]["model_id"]

    model_id = request.model or detected_model_id
    if is_unsafe:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="GLaDOS has marked your request unfit for ai consumption"
        )

    model = model_split.split(str(model_id))


    return {
        "blocked": is_unsafe,
        "model_name": model,
        "redacted_prompt": "\n".join(redacted_texts),
    }
if __name__ == "__main__":
    main()
