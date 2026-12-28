"""Gives every request an ID, adds it to the response, and logs one line per request."""

import logging
import re
import time
import uuid

from fastapi import FastAPI, Request

from app.request_context import request_id_var

logger = logging.getLogger("app.request")

# Accept an ID sent by the caller only if it looks harmless.
_VALID_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def register_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if _VALID_ID.match(incoming) else uuid.uuid4().hex
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        # Log the path only. Query strings can contain tokens.
        fields = {"method": request.method, "path": request.url.path}
        try:
            response = await call_next(request)
        except Exception:
            fields["duration_ms"] = int((time.perf_counter() - start) * 1000)
            logger.exception("request crashed", extra=fields)
            raise
        else:
            fields["duration_ms"] = int((time.perf_counter() - start) * 1000)
            fields["status_code"] = response.status_code
            logger.info("request finished", extra=fields)
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            request_id_var.reset(token)
