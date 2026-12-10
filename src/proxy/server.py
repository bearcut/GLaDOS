from accelerate.commands.menu.keymap import i
from fsspec import asyn
from pyexpat import model
from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
from enum import StrEnum
import yaml
from pathlib import Path
from models.mmbert import MMBertBackbone
from preprocessor.normalizer import PreTokenizerNormalizer
from proxy.ring_buffer import OutputRingBuffer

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

#class resp(BaseModel):

app = FastAPI(title="GlaDos Inspection Proxy")

@app.get("/v1/models")
def model_info():
    return active_model

if __name__ == "__main__":
    main()
