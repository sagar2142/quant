"""Allow orders again after a stop -- MASTER_PLAN §8.

The console can stop trading and cannot start it again. Stopping is safe in
every direction, so it is one word and a reason; resuming is the last thing
between a known-bad state and the market, so it is typed here, by somebody who
gives their name and says what was fixed.

**It asks the running API rather than editing the record.** The halt lives in
two places, the API's memory and the database. A command that changed only the
database would report success while the process that sends orders went on
refusing them.

    python -m apps.cli.release_stop --operator NAME --reason "feed is back"
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable

import httpx

from core.config import settings

__all__ = ["run"]

#: Long enough for the API to save the release, which it does before answering.
TIMEOUT_SECONDS = 15.0

Post = Callable[..., httpx.Response]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Release the stop switch so orders can be sent")
    parser.add_argument("--operator", required=True, help="Who is releasing it")
    parser.add_argument("--reason", required=True, help="What was fixed")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("NEUTRON_API_PORT", "8000")),
        help="Port of the running API. Defaults to NEUTRON_API_PORT, else 8000.",
    )
    return parser.parse_args(argv)


def _explain(response: httpx.Response) -> str:
    """The API's own reason for refusing, or its status when it gave none."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return detail if isinstance(detail, str) else f"HTTP {response.status_code}"


def run(argv: list[str] | None = None, post: Post = httpx.post) -> int:
    args = parse_args(argv)
    if not settings.api_token:
        print("NEUTRON_API_TOKEN is not set in .env, so the API accepts no release.")
        return 1

    # Loopback only. The token is sent with the request, and there is no
    # reason for it to leave this machine.
    url = f"http://127.0.0.1:{args.port}/kill/release"
    try:
        response = post(
            url,
            json={"operator": args.operator, "reason": args.reason},
            headers={"Authorization": f"Bearer {settings.api_token}"},
            timeout=TIMEOUT_SECONDS,
        )
    except httpx.ConnectError:
        print(f"No API is running on port {args.port}. Start it with .\\dev.ps1 and try again.")
        print("Any stop that was saved is still in force.")
        return 1
    except httpx.TransportError:
        # Not "still stopped": the request may have arrived before the
        # connection was lost or the wait ran out.
        print("The API did not answer. Check the console before assuming either way.")
        return 1

    if response.status_code != httpx.codes.OK:
        print(f"Not released: {_explain(response)}")
        return 1

    print(f"Released by {args.operator}: {args.reason}")
    print("Orders are allowed again wherever the other live-trading locks allow them.")
    return 0


if __name__ == "__main__":
    sys.exit(run())
