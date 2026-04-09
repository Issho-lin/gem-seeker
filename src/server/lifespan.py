import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.mongodb import MongoDBSaver

from src.config.loader import get_bool_env, get_str_env, get_int_env

from .state import app_state

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    
    logger.info("Startup==== %s", app.title)
    # 获取是否启用了 LangGraph 的状态持久化 (Checkpointer) 功能
    checkpoint_saver = get_bool_env("LANGGRAPH_CHECKPOINT_SAVER", False)
    # 获取用于持久化的数据库连接字符串 (例如 postgresql://... 或 mongodb://...)
    checkpoint_url = get_str_env("LANGGRAPH_CHECKPOINT_DB_URL", "")

    # 如果没有开启持久化功能，或者没有配置数据库 URL
    if not checkpoint_saver or not checkpoint_url:
        # 记录信息：未配置持久化，跳过连接池初始化
        logger.info("Checkpoint saver not configured, skipping connection pool initialization")
    else:
        # 初始化 PostgreSQL 连接池
        # 如果连接字符串以 "postgresql://" 开头，说明使用的是 PG 数据库
        if checkpoint_url.startswith("postgresql://"):
            # 获取 PG 连接池的最小连接数，默认 5
            pool_min_size = get_int_env("PG_POOL_MIN_SIZE", 5)
            # 获取 PG 连接池的最大连接数，默认 20
            pool_max_size = get_int_env("PG_POOL_MAX_SIZE", 20)
            # 获取 PG 连接池的超时时间，默认 60 秒
            pool_timeout = get_int_env("PG_POOL_TIMEOUT", 60)

            # 配置 psycopg (PG 的 Python 驱动) 的连接参数
            connection_kwargs = {
                "autocommit": True,         # 开启自动提交事务
                "prepare_threshold": 0,     # 禁用预编译语句缓存 (在某些连接池模式下更安全)
                "row_factory": dict_row,    # 设置查询结果返回字典(dict)而不是元组(tuple)
            }

            # 打印正在初始化 PG 连接池的日志信息
            logger.info(
                f"Initializing global PostgreSQL connection pool: "
                f"min_size={pool_min_size}, max_size={pool_max_size}, timeout={pool_timeout}s"
            )

            try:
                # 实例化一个异步的 PostgreSQL 连接池对象
                app_state.pg_pool = AsyncConnectionPool(
                    checkpoint_url,               # 数据库连接 URL
                    kwargs=connection_kwargs,     # 连接参数
                    min_size=pool_min_size,       # 最小连接数
                    max_size=pool_max_size,       # 最大连接数
                    timeout=pool_timeout,         # 超时时间
                )

                # 正式打开并建立连接池中的连接
                await app_state.pg_pool.open()

                # 使用建立好的连接池，实例化 LangGraph 的 PG 状态保存器 (Checkpointer)
                app_state.pg_checkpointer = AsyncPostgresSaver(app_state.pg_pool)
                # 调用 setup() 方法，通常用于在数据库中自动创建所需的表结构
                await app_state.pg_checkpointer.setup()

                # 记录成功日志
                logger.info("Global PostgreSQL connection pool initialized successfully")

            except Exception as e:
                # 如果初始化失败，记录错误日志
                logger.error(f"Failed to initialize PostgreSQL connection pool: {e}")
                # 清理刚才可能创建了一半的变量
                app_state.pg_pool = None
                app_state.pg_checkpointer = None
                raise e

        # 如果连接字符串以 "mongodb://" 开头，说明使用的是 MongoDB
        elif checkpoint_url.startswith("mongodb://"):
            try:
                # 获取 MongoDB 连接池的配置
                # 最大连接数，默认 20
                # mongo_max_pool_size = get_int_env("MONGO_MAX_POOL_SIZE", 20)
                # 最小连接数，默认 5
                # mongo_min_pool_size = get_int_env("MONGO_MIN_POOL_SIZE", 5)
                # TODO: MongoDB 连接池的其他配置，如超时时间等
                # ...
                # 实例化 MongoDB 连接池对象
               
                logger.info("Global MongoDB connection pool initialized successfully")
            except Exception as e:
                # 如果初始化失败，记录错误日志
                logger.error(f"Failed to initialize MongoDB connection pool: {e}")
                # 清理刚才可能创建了一半的变量
                app_state.mongo_client = None
                app_state.mongo_checkpointer = None
                raise e
    
    yield
    
    logger.info("Shutdown==== %s", app.title)

    if app_state.pg_pool:
        logger.info("Closing global PostgreSQL connection pool")
        await app_state.pg_pool.close()
        logger.info("Global PostgreSQL connection pool closed")

    if app_state.mongo_client:
        logger.info("Closing global MongoDB connection")
        app_state.mongo_client.close()
        logger.info("Global MongoDB connection closed")
    
