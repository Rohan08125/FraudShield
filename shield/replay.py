import argparse
import asyncio
import json
import math
import re
import uuid

import httpx
import joblib
import numpy as np


def generate(stream, count, seed, stress):
    if (not re.fullmatch(r"[A-Za-z0-9_-]+", stream) or count < 1 or seed < 0
            or len(f"{stream}-{count-1:06}") > 80 or not 0 <= stress <= 1):
        raise ValueError("Invalid stream ID, count, seed or stress")
    rng = np.random.default_rng(seed)
    groups = joblib.load("artifacts/models.joblib")["simulation"]
    t = 0
    for i in range(count):
        mean, factor = groups[int(rng.random() < stress)]
        values = mean + factor @ rng.standard_normal(29)
        t += rng.exponential(.6)
        yield dict(id=f"{stream}-{i:06}", source="synthetic", stream=stream,
                   time=int(t), amount=round(float(np.expm1(values[-1].clip(0, 10))), 2),
                   vector=values[:28].tolist())


async def send(client, event):
    for attempt in range(4):
        try:
            response = await client.post("/predict", json=event)
            response.raise_for_status()
            return response.json()
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            if attempt == 3 or (isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code < 500 and exc.response.status_code != 429):
                raise
            await asyncio.sleep(.1 * 2**attempt)


async def replay(url, stream, count=200, seed=42, stress=.08, delay=.1):
    if not math.isfinite(delay) or delay < 0:
        raise ValueError("Expected a finite nonnegative delay")
    print(json.dumps(dict(source="synthetic", stream=stream)), flush=True)
    async with httpx.AsyncClient(base_url=url, timeout=15) as client:
        for event in generate(stream, count, seed, stress):
            await send(client, event)
            await asyncio.sleep(delay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, default in dict(url="http://127.0.0.1:8000", stream=uuid.uuid4().hex[:8],
                              count=200, seed=42, stress=.08, delay=.1).items():
        parser.add_argument("--"+name, default=default, type=type(default))
    args = parser.parse_args()
    if not 0 <= args.stress <= 1 or args.delay < 0 or args.count < 1:
        parser.error("Invalid stress fraction, delay or count")
    asyncio.run(replay(**vars(args)))
