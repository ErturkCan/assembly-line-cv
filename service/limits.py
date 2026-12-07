"""Request body size limit, enforced before the framework buffers the upload."""

import json

# Multipart boundaries and part headers add a little on top of the file itself.
MULTIPART_OVERHEAD_BYTES = 16 * 1024


class _BodyTooLarge(Exception):
    pass


class BodySizeLimitMiddleware:
    """Pure ASGI middleware that answers 413 when a request body exceeds `max_body_bytes`.

    A declared Content-Length over the limit is rejected before any body is read. Bodies
    without a usable Content-Length (chunked uploads) are counted as they arrive and
    aborted once they pass the limit, so an oversized upload is never fully spooled.
    """

    def __init__(self, app, max_body_bytes: int, paths: tuple[str, ...] = ("/detect",)):
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.paths = paths

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in self.paths:
            await self.app(scope, receive, send)
            return

        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None:
            try:
                too_big = int(declared) > self.max_body_bytes
            except ValueError:
                await self._reject(send, 400, "invalid Content-Length")
                return
            if too_big:
                await self._reject(send, 413, f"request body larger than {self.max_body_bytes} bytes")
                return

        received = 0
        exceeded = False
        response_started = False

        async def limited_receive():
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    exceeded = True
                    raise _BodyTooLarge
            return message

        async def guarded_send(message):
            nonlocal response_started
            # Once the limit is hit the app may still try to answer (for example a 400 from
            # the form parser that saw the aborted read). Drop that and send 413 instead.
            if exceeded:
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _BodyTooLarge:
            pass
        if exceeded and not response_started:
            await self._reject(send, 413, f"request body larger than {self.max_body_bytes} bytes")

    @staticmethod
    async def _reject(send, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})
