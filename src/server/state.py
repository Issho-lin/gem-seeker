from typing import Optional, Any
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.mongodb import MongoDBSaver

class AppState:
    pg_pool: Optional[AsyncConnectionPool] = None
    pg_checkpointer: Optional[AsyncPostgresSaver] = None
    
    mongo_client: Optional[Any] = None
    mongo_checkpointer: Optional[MongoDBSaver] = None

app_state = AppState()
