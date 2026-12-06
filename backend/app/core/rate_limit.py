import ipaddress
import logging
import math
import threading
import time
from collections import OrderedDict, deque
from typing import Deque, Dict, List, Optional, Tuple

from fastapi import HTTPException, Request, status

from app.config import settings

logger = logging.getLogger(__name__)


def _parse_trusted_networks(
    trusted_proxies: Optional[List[str]],
) -> List[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    networks: List[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for raw in trusted_proxies or []:
        entry = (raw or "").strip()
        if not entry:
            continue
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
        except ValueError:
            logger.warning("Ignoring invalid TRUSTED_PROXIES entry: %s", entry)
    return networks


def _is_trusted_ip(
    ip_str: str,
    trusted_nets: List[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return False
    return any(addr in net for net in trusted_nets)


def extract_client_ip(
    request: Request,
    trusted_proxies: Optional[List[str]] = None,
) -> str:
    """
    Extract the real client IP while preventing X-Forwarded-For spoofing.
    Ignores forwarded headers unless the immediate peer IP belongs to TRUSTED_PROXIES.
    """
    direct_ip = request.client.host if request.client and request.client.host else "unknown"
    proxies = settings.TRUSTED_PROXIES if trusted_proxies is None else trusted_proxies
    trusted_nets = _parse_trusted_networks(proxies)

    if not trusted_nets or not _is_trusted_ip(direct_ip, trusted_nets):
        return direct_ip

    xff = request.headers.get("x-forwarded-for", "")
    if not xff:
        return direct_ip

    valid_ips: List[str] = []
    for part in xff.split(","):
        candidate = part.strip()
        if not candidate:
            continue
        try:
            valid_ips.append(str(ipaddress.ip_address(candidate)))
        except ValueError:
            continue

    if not valid_ips:
        return direct_ip

    for ip in reversed(valid_ips):
        if not _is_trusted_ip(ip, trusted_nets):
            return ip

    return valid_ips[0]


class RateLimiter:
    """Thread-safe bounded in-memory sliding-window rate limiter with TTL eviction."""

    def __init__(self, max_keys: int = 10000, sweep_interval: float = 30.0) -> None:
        self._lock = threading.Lock()
        self._max_keys = max(1, int(max_keys))
        self._sweep_interval = float(sweep_interval)
        self._last_sweep = time.monotonic()
        self._buckets: "OrderedDict[str, Deque[float]]" = OrderedDict()
        self._expiries: Dict[str, float] = {}

    def _sweep_expired(self, now: float, cutoff: float) -> None:
        expired_keys = [
            k
            for k, bucket in self._buckets.items()
            if not bucket or bucket[-1] <= cutoff or self._expiries.get(k, 0.0) <= now
        ]
        for k in expired_keys:
            self._buckets.pop(k, None)
            self._expiries.pop(k, None)
        self._last_sweep = now

    def check_rate_limit(
        self,
        key: str,
        max_requests: int,
        window_seconds: int,
    ) -> Tuple[bool, int]:
        """Record an attempt when allowed, returning (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            if now - self._last_sweep >= self._sweep_interval:
                self._sweep_expired(now, cutoff)

            if max_requests <= 0:
                return False, max(1, int(math.ceil(window_seconds)))

            bucket = self._buckets.get(key)
            if bucket is None:
                if len(self._buckets) >= self._max_keys:
                    self._sweep_expired(now, cutoff)
                while len(self._buckets) >= self._max_keys:
                    evicted_key, _ = self._buckets.popitem(last=False)
                    self._expiries.pop(evicted_key, None)
                bucket = deque()
                self._buckets[key] = bucket
            else:
                self._buckets.move_to_end(key)
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()

            if len(bucket) >= max_requests:
                oldest = bucket[0]
                retry_after = max(1, int(math.ceil(window_seconds - (now - oldest))))
                return False, retry_after

            bucket.append(now)
            self._expiries[key] = now + window_seconds
            return True, 0

    def reset(self) -> None:
        """Clear all rate-limit buckets (intended for unit tests)."""
        with self._lock:
            self._buckets.clear()
            self._expiries.clear()
            self._last_sweep = time.monotonic()


auth_rate_limiter = RateLimiter(max_keys=settings.RATE_LIMIT_MAX_KEYS)
api_rate_limiter = RateLimiter(max_keys=settings.RATE_LIMIT_MAX_KEYS)


def _rate_limit_route_key(request: Request) -> str:
    """Use matched FastAPI route template when available so random path params cannot bypass rate limits."""
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    return str(route_path or request.url.path)


def enforce_auth_rate_limit(request: Request) -> None:
    """FastAPI dependency enforcing sliding-window rate limits on auth endpoints."""
    client_ip = extract_client_ip(request)
    key = f"{client_ip}:{_rate_limit_route_key(request)}"
    allowed, retry_after = auth_rate_limiter.check_rate_limit(
        key=key,
        max_requests=settings.AUTH_RATE_LIMIT_MAX_ATTEMPTS,
        window_seconds=settings.AUTH_RATE_LIMIT_WINDOW_SECONDS,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many authentication requests. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


def enforce_api_rate_limit(request: Request) -> None:
    """FastAPI dependency enforcing sliding-window rate limits on expensive API endpoints."""
    client_ip = extract_client_ip(request)
    key = f"{client_ip}:{_rate_limit_route_key(request)}"
    allowed, retry_after = api_rate_limiter.check_rate_limit(
        key=key,
        max_requests=settings.API_RATE_LIMIT_MAX_REQUESTS,
        window_seconds=settings.API_RATE_LIMIT_WINDOW_SECONDS,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many API requests. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )
