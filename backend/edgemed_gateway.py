"""EdgeMed security gateway for Cloudflare Tunnel."""

import asyncio
import secrets
import time
from collections import deque
from urllib.parse import urlsplit

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware


LOCAL = "http://127.0.0.1:8000"
LIMIT = 11 * 1024 * 1024  # 11 MB including upload overhead


def gateway(origin, code):

    app = FastAPI(
        docs_url=None,
        redoc_url=None,
        openapi_url=None
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin],
        allow_methods=["POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    active = asyncio.Lock()
    recent = deque()

    @app.post("/predict")
    async def predict(request: Request):

        # Check the frontend origin
        if request.headers.get("origin") != origin:
            return Response(status_code=403)

        # Verify the private session code
        auth = request.headers.get("authorization", "").encode()

        if not secrets.compare_digest(
            auth,
            ("Bearer " + code).encode()
        ):
            return Response(status_code=401)

        # Limit requests to prevent excessive CPU usage
        now = time.monotonic()

        while recent and recent[0] < now - 60:
            recent.popleft()

        if active.locked() or len(recent) >= 12:
            return Response(status_code=429)

        recent.append(now)

        # Validate uploaded content
        kind = request.headers.get("content-type", "")

        if not kind.lower().startswith("multipart/form-data;"):
            return Response(status_code=415)

        async with active:
            body = bytearray()

            try:
                async with asyncio.timeout(45):
                    async for chunk in request.stream():

                        if len(body) + len(chunk) > LIMIT:
                            return Response(status_code=413)

                        body.extend(chunk)

                # Forward the image to the existing FastAPI backend
                async with httpx.AsyncClient(
                    timeout=120,
                    trust_env=False
                ) as client:

                    result = await client.post(
                        LOCAL + "/predict",
                        content=bytes(body),
                        headers={"Content-Type": kind}
                    )

            except (TimeoutError, httpx.HTTPError):
                return Response(status_code=503)

            if result.status_code != 200:
                return Response(status_code=result.status_code)

            # Return classification, confidence and heatmap
            return Response(
                result.content,
                media_type="application/json",
                headers={"Cache-Control": "no-store"}
            )

    return app


if __name__ == "__main__":

    # Verify all four ML models are ready
    status = httpx.get(
        LOCAL + "/models/status",
        timeout=15,
        trust_env=False
    ).json()["models"]

    if len(status) != 4 or not all(
        model["ready"] for model in status.values()
    ):
        raise SystemExit(
            "Start all four models on port 8000 first."
        )

    print("\nAll four EdgeMed models are ready!")

    # Ask for the deployed frontend URL
    origin = input(
        "\nPaste your deployed Vercel website URL: "
    ).strip().rstrip("/")

    url = urlsplit(origin)

    if not (
        url.scheme == "https"
        and url.netloc.endswith(".vercel.app")
        and url.hostname == url.netloc
        and origin == "https://" + url.netloc
    ):
        raise SystemExit(
            "Use the exact https://....vercel.app address "
            "without a path."
        )

    # Generate a random private session code
    code = secrets.token_urlsafe(20)

    print("\n========================================")
    print("       EDGEMED SECURITY GATEWAY")
    print("========================================")
    print("Allowed frontend:", origin)
    print("Private session code:", code)
    print("Gateway port: 8001")
    print("========================================\n")
    print("Share the session code only with your team.\n")

    uvicorn.run(
        gateway(origin, code),
        host="127.0.0.1",
        port=8001,
        access_log=False
    )
