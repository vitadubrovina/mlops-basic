"""HTTP-инференс Iris с предобработкой внутри ONNX."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from os import getenv
from secrets import compare_digest

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, FiniteFloat

from mlops_basic.iris.inference import predict_logits


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    app.state.api_key = getenv("IRIS_API_KEY", "").encode()
    app.state.model_version = getenv("IRIS_MODEL_VERSION", "local")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    app.state.session = ort.InferenceSession(
        getenv("IRIS_MODEL_PATH", "/models/iris.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    yield


app = FastAPI(lifespan=lifespan)


class Sample(BaseModel):
    features: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(sample: Sample, request: Request, response: Response) -> dict[str, int]:
    key = request.app.state.api_key
    if key and not compare_digest(request.headers.get("x-api-key", "").encode(), key):
        raise HTTPException(status_code=401, detail="Invalid API key")
    if max(map(abs, sample.features)) > float(np.finfo(np.float32).max):
        raise HTTPException(status_code=422, detail="Features must fit into float32")
    features = np.asarray([sample.features], dtype=np.float32)
    logits = predict_logits(request.app.state.session, features)
    response.headers["X-Model-Version"] = request.app.state.model_version
    return {"class_id": int(logits.argmax(axis=1)[0])}
