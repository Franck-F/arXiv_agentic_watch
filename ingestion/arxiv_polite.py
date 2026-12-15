import functools
import threading
import time

import httpx

MIN_INTERVAL = 3.5
_lock = threading.Lock()
_last_call = 0.0


def arxiv_polite(retries: int = 2):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            global _last_call
            with _lock:
                for attempt in range(retries + 1):
                    time.sleep(max(0.0, MIN_INTERVAL - (time.monotonic() - _last_call)))
                    try:
                        return fn(*args, **kwargs)
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code not in (429, 503) or attempt == retries:
                            raise
                    except (httpx.ReadTimeout, httpx.ConnectTimeout):
                        if attempt == retries:
                            raise
                    finally:
                        _last_call = time.monotonic()
                    time.sleep(10 * (attempt + 1))
        return wrapper
    return deco


def ttl_cache(seconds: float = 3600):
    def deco(fn):
        store: dict = {}

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))
            hit = store.get(key)
            if hit and time.monotonic() - hit[0] < seconds:
                return hit[1]
            value = fn(*args, **kwargs)
            store[key] = (time.monotonic(), value)
            return value
        return wrapper
    return deco