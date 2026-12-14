# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live inserts into a running chat completion.

A chat completion sent with ``vllm_xargs={"insertable": 1}`` runs as a
streaming-input session. ``POST /v1/insert`` with ``{"request_id": ...,
"text": ...}`` (or ``"token_ids"``) adds tokens to that reply's context at its
next step: the scheduler cuts the running chunk there, keeps every token
sampled so far, and the reply goes on after the inserted tokens in the same
stream. Inserted tokens are context, not output.
"""

import asyncio

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from vllm.engine.protocol import StreamingInput
from vllm.inputs import TokensPrompt
from vllm.sampling_params import SamplingParams

router = APIRouter()
SESSIONS: dict[str, tuple[asyncio.Queue, SamplingParams]] = {}


def insertable(request) -> bool:
    return bool((request.vllm_xargs or {}).get("insertable"))


async def generate(
    engine_client, key, engine_input, sampling_params, request_id, **kwargs
):
    # Streaming inputs reject these; they only gate structured output after reasoning.
    kwargs.pop("reasoning_ended", None)
    kwargs.pop("reasoning_parser_kwargs", None)
    queue: asyncio.Queue[StreamingInput | None] = asyncio.Queue()
    SESSIONS[key] = (queue, sampling_params)

    async def inputs():
        yield StreamingInput(engine_input)
        while (chunk := await queue.get()) is not None:
            yield chunk

    try:
        async for output in engine_client.generate(
            inputs(), sampling_params, request_id, **kwargs
        ):
            out = output.outputs[0]
            cut = out.finish_reason == "stop" and out.stop_reason == "insert"
            output.finished = out.finish_reason is not None and not cut
            if cut:
                out.finish_reason = out.stop_reason = None
            yield output
            if output.finished:
                return
    finally:
        SESSIONS.pop(key, None)
        queue.put_nowait(None)


@router.post("/v1/insert")
async def insert(raw_request: Request):
    body = await raw_request.json()
    session = SESSIONS.get(body.get("request_id"))
    if session is None:
        return JSONResponse({"error": "no running insertable reply"}, status_code=404)
    queue, params = session
    ids = body.get("token_ids")
    if ids is None:
        tokenizer = raw_request.app.state.engine_client.renderer.get_tokenizer()
        ids = tokenizer.encode(body.get("text", ""), add_special_tokens=False)
    if not ids:
        return JSONResponse({"error": "empty insert"}, status_code=400)
    params = params.clone()
    params.extra_args = {**(params.extra_args or {}), "insert": True}
    queue.put_nowait(StreamingInput(TokensPrompt(prompt_token_ids=ids), params))
    return JSONResponse({"tokens": len(ids)})


def attach_router(app: FastAPI):
    app.include_router(router)
