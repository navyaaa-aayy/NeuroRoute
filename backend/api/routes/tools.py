
import ipaddress
import logging
import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status

from backend.core.config import settings
from backend.core.rate_limiter import RateLimiter
from backend.schemas.tool import (
    ToolExecutionRequest,
    ToolExecutionResponse,
)
from backend.tools.execution_service import ToolExecutionService
from backend.tools.tool_manager import get_tool_execution_service

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/tools",
    tags=["Tools"],
)

# In-memory limiter: 30 tool requests per client per minute.
tool_rate_limiter = RateLimiter(
    max_requests=30,
    window_seconds=60,
)


def verify_tool_api_key(
    api_key: str | None = Header(
        default=None,
        alias="X-API-Key",
    ),
) -> None:
    configured_key = settings.TOOL_API_KEY

    if not configured_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Tool execution authentication is not configured.",
        )

    if not api_key or not secrets.compare_digest(
        api_key,
        configured_key,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def get_trusted_proxy_networks():
    configured_proxies = settings.TRUSTED_PROXY_IPS

    networks = []

    for proxy in configured_proxies.split(","):
        proxy = proxy.strip()

        if not proxy:
            continue

        try:
            networks.append(ipaddress.ip_network(proxy, strict=False))
        except ValueError:
            logger.warning(
                "Ignoring invalid trusted proxy configuration entry."
            )

    return networks


def get_client_identifier(request: Request) -> str:
    if request.client is None:
        return "unknown"

    direct_client_ip = request.client.host

    try:
        direct_address = ipaddress.ip_address(direct_client_ip)
    except ValueError:
        return direct_client_ip

    trusted_networks = get_trusted_proxy_networks()

    is_trusted_proxy = any(
        direct_address in network
        for network in trusted_networks
    )

    if not is_trusted_proxy:
        return str(direct_address)

    forwarded_for = request.headers.get("X-Forwarded-For")

    if not forwarded_for:
        return str(direct_address)

    forwarded_addresses = []

    for address in forwarded_for.split(","):
        try:
            forwarded_addresses.append(
                ipaddress.ip_address(address.strip())
            )
        except ValueError:
            return str(direct_address)

    # Walk from the nearest forwarded address toward the original client.
    # Skip trusted proxies and select the first untrusted address.
    for address in reversed(forwarded_addresses):
        is_forwarded_proxy = any(
            address in network
            for network in trusted_networks
        )

        if not is_forwarded_proxy:
            return str(address)

    return str(forwarded_addresses[0]) if forwarded_addresses else str(
        direct_address
    )


def enforce_tool_rate_limit(request: Request) -> None:
    client_id = get_client_identifier(request)

    if not tool_rate_limiter.is_allowed(client_id):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Tool execution rate limit exceeded. Try again later.",
            headers={"Retry-After": "60"},
        )


@router.post(
    "/execute",
    response_model=ToolExecutionResponse,
    dependencies=[
        Depends(verify_tool_api_key),
        Depends(enforce_tool_rate_limit),
    ],
)
def execute_tool(
    request: ToolExecutionRequest,
    service: ToolExecutionService = Depends(
        get_tool_execution_service
    ),
) -> ToolExecutionResponse:
    try:
        result = service.execute(
            tool_name=request.tool_name,
            arguments=request.arguments,
        )

        return ToolExecutionResponse(
            success=result.success,
            tool_name=result.tool_name,
            output=result.output,
            error=result.error,
            error_type=result.error_type,
            execution_time_ms=result.execution_time_ms,
        )

    except Exception as exc:
        logger.error(
            "Unexpected tool execution API failure",
            extra={
                "tool_name": request.tool_name,
                "error_type": type(exc).__name__,
            },
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal tool execution error occurred.",
        ) from None
