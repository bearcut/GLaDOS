from fastapi import FastAPI
import uvicorn

from models.multihead_mmbert import MultiHeadMMBertGateway
from preprocessor.normalizer import PreTokenizerNormalizer
from proxy.ring_buffer import OutputRingBuffer

app = FastAPI(title="GlaDos Inspection Proxy")


def main():
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
