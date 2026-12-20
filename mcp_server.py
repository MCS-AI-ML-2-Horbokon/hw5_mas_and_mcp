"""
Альтернативна точка запуску спільного HTTP-сервера сайту та MCP.
"""

import uvicorn

from config import SERVER_HOST, SERVER_PORT
from server import app

if __name__ == "__main__":
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT)
