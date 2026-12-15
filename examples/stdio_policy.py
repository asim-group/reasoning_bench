"""Expose the example policy over stdin and stdout. Log only to stderr."""

import base64
import io
import json
import sys

from python_policy import Policy


def decode(obs):
    if "rgb" in obs:
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(base64.b64decode(obs["rgb"]))) as image:
            obs["rgb"] = np.array(image.convert("RGB"))
    return obs


def main():
    policy = Policy()
    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "reset":
            policy.reset()
            reply = {"ok": True}
        elif request["op"] == "act":
            reply = {"action": policy.act(decode(request["obs"]))}
        else:
            reply = {"error": "Unsupported operation"}
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
