from sympy.printing.numpy import func
from operator import le, ge
from sympy import false
from sympy.logic import inference
from sympy.physics.units import me, temperature
from xxlimited import Str
from typing import List, Any
from accelerate.commands.menu.keymap import i
from fsspec import asyn
from pyexpat import model
from fastapi import FastAPI
from pydantic import BaseModel,Field
from enum import StrEnum
from typing import Annotated,Literal
import yaml
from pathlib import Path
from models.mmbert import MMBertBackbone
from preprocessor.normalizer import PreTokenizerNormalizer
from proxy.ring_buffer import OutputRingBuffer
from inference import GlaDosPipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODELS_CONFIG = PROJECT_ROOT / "configs" / "models.yaml"
FALLBACK_MODELS_CONFIG = PROJECT_ROOT / "configs" / "model.yaml"

with open(DEFAULT_MODELS_CONFIG,"r") as file:
    raw_models = yaml.safe_load(file)

#get active models
active_model = {}
for items in raw_models["models"]:
    if items["enabled"] == True:
        active_model.update({items["name"]:items["id"]})

models = StrEnum("models",active_model)

#start the model from checkpoints
# pipe = GlaDosPipeline()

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
async def get_response(response : ChatCompletionRequest):
   return response

if __name__ == "__main__":
    main()
