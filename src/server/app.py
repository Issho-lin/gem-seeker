import logging

from typing import Optional, Any
from psycopg_pool import AsyncConnectionPool

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routes import router
from .lifespan import lifespan

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="GemSeeker API",
    description="API for GemSeeker",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)