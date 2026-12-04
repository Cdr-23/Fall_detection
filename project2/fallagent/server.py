"""Project 2 server (FastAPI). Minimal version: health check and the event stream.

Run:  .venv/bin/python -m uvicorn fallagent.server:app --app-dir project2 --port 8443
"""
import asyncio
import json

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from . import bus

app = FastAPI(title="Fall alert agent")


@app.on_event("startup")
async def _startup():
    bus.attach(asyncio.get_running_loop())


@app.get("/health")
async def health():
    return {"ok": True}


@app.websocket("/ws/events")
async def events(ws: WebSocket):
    """Every bus event, as JSON, for the console."""
    await ws.accept()
    q = bus.subscribe()
    try:
        while True:
            await ws.send_text(json.dumps(await q.get()))
    except WebSocketDisconnect:
        pass
    finally:
        bus.unsubscribe(q)
