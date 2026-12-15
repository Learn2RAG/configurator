'''
MCP server for accessing Learn2RAG.
'''
from operator import itemgetter
from typing import (
    Any,
    AsyncGenerator,
    List,
    Optional,
)
import asyncio
import json
import logging

from mcp.server import MCPServer
from mcp.server.mpcserver import Context
from mcp.server.transport_security import TransportSecuritySettings

from ..pipeline.operators import BasicPipeline
from ..pipeline.operators.base import BaseOperator

logger = logging.getLogger(__name__)


async def get_response(pipeline: BaseOperator, query: str) -> Any:
    return await pipeline(inputs={
        'question': query,
        'user_auths': {},
        'history': [],
    })


def build_mcp() -> int:
    mcp = MCPServer('Learn2RAG')

    pipeline: BaseOperator = BasicPipeline()

    @mcp.tool()
    def response(query: str, context: Context) -> str:
        '''
        Processes the query as a prompt to RAG AI chat and returns a text response.

        No support for per-document access control, only the public documents are retrieved.
        '''
        return await get_response(pipeline, query)

    return mcp


def build_app() -> int:
    mcp = build_mcp()
    transport_security = TransportSecuritySettings(
        allowed_hosts=['*'],
        allowed_origins=['*'],
    )
    return mcp.streamable_http_app(transport_security=transport_security)
