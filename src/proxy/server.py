from sympy.logic import inference
from sympy.physics.units import me
from xxlimited import Str
from typing import List
from accelerate.commands.menu.keymap import i
from fsspec import asyn
from pyexpat import model
from fastapi import FastAPI
from pydantic import BaseModel
from enum import StrEnum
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
pipe = GlaDosPipeline()

class message(BaseModel):
    role: str
    content: str

class response(BaseModel):
    model: str | None
    messages: list[message] = []

app = FastAPI(title="GlaDos Inspection Proxy")

@app.get("/v1/models")
def model_info():
    return active_model

@app.post("/v1/chat/completion")
async def get_response(response : response):
    result = pipe.inspect(response.messages[1].content)
    return result

if __name__ == "__main__":
    main()
