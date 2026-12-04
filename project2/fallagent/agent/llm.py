"""B11 - Local LLM client (Ollama) for the agent, and parsing of its one-step JSON.

No native tool calling: every turn returns {"thought", "tool", "args"}, forced by the JSON schema
(Ollama `format=`). Model: LLM_MODEL (gemma3:4b, results/p2_model_choice.md), shared with the
visual check, so it stays loaded. Any policy with the same `step(system, user, state)` coroutine
can replace it (the simulator's expert policy, test fakes).
"""
import asyncio
import json
import time

from .. import config
from .prompts import SCHEMA, TOOL_NAMES

TURN_TIMEOUT_S = 20.0
MAX_THOUGHT_WORDS = 30


class OllamaLLM:
    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = TURN_TIMEOUT_S):
        import ollama
        self.model = model or config.LLM_MODEL
        self.timeout = timeout
        self.client = ollama.Client(host=host or config.OLLAMA_HOST, timeout=timeout)
        self.last_latency_s = 0.0

    def _chat(self, system: str, user: str) -> str:
        r = self.client.chat(model=self.model, format=SCHEMA, keep_alive="30m",
                             options={"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 200},
                             messages=[{"role": "system", "content": system},
                                       {"role": "user", "content": user}])
        return r["message"]["content"]

    async def step(self, system: str, user: str, state=None) -> str:
        t0 = time.time()
        try:
            return await asyncio.wait_for(asyncio.to_thread(self._chat, system, user), self.timeout)
        finally:
            self.last_latency_s = round(time.time() - t0, 2)


def parse_step(raw: str) -> tuple[dict | None, str | None]:
    """(step, None) when valid; (None, 'invalid: ...') or (None, 'unknown_tool: ...') otherwise."""
    try:
        d = json.loads(raw)
    except (TypeError, ValueError) as e:
        return None, f"invalid: not JSON ({type(e).__name__})"
    if not isinstance(d, dict):
        return None, "invalid: not a JSON object"
    tool = d.get("tool")
    if not isinstance(tool, str) or not tool:
        return None, "invalid: missing tool"
    if tool not in TOOL_NAMES:
        return None, f"unknown_tool: {tool[:40]}"
    args = d.get("args", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None, "invalid: args is not an object"
    thought = " ".join(str(d.get("thought", "")).split()[:MAX_THOUGHT_WORDS])
    return {"thought": thought, "tool": tool, "args": args}, None
