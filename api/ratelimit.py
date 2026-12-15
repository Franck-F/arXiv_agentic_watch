import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException

from api.security import current_user


class RateLimiter:
    def __init__(self, max_calls: int, window_s: float):
        self.max_calls, self.window_s = max_calls, window_s
        self.calls: dict[str, deque] = defaultdict(deque)

    def check(self, key: str) -> int:
        now = time.monotonic()
        q = self.calls[key]
        while q and now - q[0] > self.window_s:
            q.popleft()
        if len(q) >= self.max_calls:
            return int(self.window_s - (now - q[0])) + 1
        q.append(now)
        return 0


chat_limiter = RateLimiter(max_calls=10, window_s=60)


def limit_chat(user: str = Depends(current_user)) -> str:
    retry_after = chat_limiter.check(user)
    if retry_after:
        raise HTTPException(429, "Trop de requêtes", headers={"Retry-After": str(retry_after)})
    return user