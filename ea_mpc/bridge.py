# SPDX-License-Identifier: Apache-2.0
"""One EA-MPC session per simulation, driven by a line-delimited JSON stream."""

import json
import os
from pathlib import Path
import sys


def serve(scenario: Path, weight: float) -> int:
    from ea_mpc.controller import Controller

    controller = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request["op"] == "configure" and controller is None:
                controller = Controller(json.loads(scenario.read_text(encoding="utf-8")), weight)
                reply = {"ok": True}
            elif request["op"] == "step" and controller is not None:
                data = request["input"]
                command = controller.step(data["time"], data["X"], data["execution"])
                reply = {"ok": True, "command": command.tolist()}
            else:
                raise ValueError("Expected configure once, followed by step requests")
            print(json.dumps(reply, allow_nan=False, separators=(",", ":")), flush=True)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            print(json.dumps({"ok": False, "error": message}), flush=True)
            return 1
    return 0


if __name__ == "__main__":
    # Keep dense linear algebra single-threaded within this worker only.
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.exit(serve(Path(sys.argv[1]), float(sys.argv[2])))
