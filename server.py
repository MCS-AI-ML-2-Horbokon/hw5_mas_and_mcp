"""
Спільний ASGI-застосунок FastAPI для SPA, чату, оглядів і MCP.
"""

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.chat import router as chat_router
from backend.mcp import mcp
from backend.web import frontend, router
from config import SERVER_HOST, SERVER_PORT

mcp_app = mcp.http_app(
    path="/mcp",
    stateless_http=True,
    json_response=True,
)
app = FastAPI(title="Огляди наукових статей", lifespan=mcp_app.lifespan)
app.include_router(router)
app.include_router(chat_router)
app.mount("/assets", StaticFiles(directory=frontend / "assets", check_dir=False))
app.mount("/", mcp_app)

if __name__ == "__main__":
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT)
