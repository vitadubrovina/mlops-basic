"""Counts sequential predictions through the ClusterIP during a rollout."""

import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


def main() -> None:
    successful = failed = 0
    deadline = time.monotonic() + 145
    sentinel = Path("/tmp/rollout-complete")
    request = Request(
        "http://iris/predict",
        data=b'{"features":[5.1,3.5,1.4,0.2]}',
        headers={"Content-Type": "application/json"},
    )
    print("PROBE_STARTED", flush=True)
    while time.monotonic() < deadline and not sentinel.exists():
        try:
            with urlopen(request, timeout=2) as response:
                if response.status != 200 or json.load(response)["class_id"] != 0:
                    raise ValueError("Unexpected prediction")
                successful += 1
        except Exception:
            failed += 1
        time.sleep(0.1)
    print(json.dumps({"successful": successful, "failed": failed}), flush=True)
    if not successful or failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
