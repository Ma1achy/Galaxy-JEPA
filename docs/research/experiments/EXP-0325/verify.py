"""Manufactured judge boundary. The broker and local parent are trusted code."""
import argparse
import ast
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import shutil
import struct
import subprocess
import tempfile
import zlib


ROOT = Path(__file__).resolve().parent
ENV = {"LANG": "C", "TZ": "UTC"}
GUEST_SHA256 = "44be0d873d67c54c4fdf638233c492e2cc013c692efeeb7f6c1c34f6f183af4f"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha256(value).hexdigest()


def prompt_from(source):
    tree = ast.parse(source.read_bytes())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "FROZEN_SCORING_SINGLE_PROMPT":
                prompt = ast.literal_eval(node.value)
                if isinstance(prompt, str):
                    return prompt
    raise ValueError("Frozen prompt literal not found in declared source")


def manufactured_png():
    def chunk(tag, data):
        return (
            struct.pack("!I", len(data)) + tag + data
            + struct.pack("!I", zlib.crc32(tag + data))
        )

    return (
        bytes([137, 80, 78, 71, 13, 10, 26, 10])
        + chunk(b"IHDR", struct.pack("!2I5B", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes([0, 17, 76, 153])))
        + chunk(b"IEND", b"")
    )


def node_run(node, script, args=(), request=b"", cwd=ROOT):
    return subprocess.run(
        [node, "--permission", f"--allow-fs-read={script}", str(script), *args],
        input=request,
        capture_output=True,
        check=False,
        env=ENV,
        cwd=cwd,
        close_fds=True,
        timeout=8,
    )


def accept_reply(reply, pending):
    require(
        isinstance(reply, dict)
        and set(reply) == {"nonce", "request_sha256", "guest_sha256", "witness"},
        "Malformed private response",
    )
    nonce = reply["nonce"]
    require(isinstance(nonce, str) and nonce in pending, "Unknown or replayed private nonce")
    expected_digest, expected_witness = pending[nonce]
    require(reply["guest_sha256"] == GUEST_SHA256, "Unrecognized manufactured evaluator")
    require(reply["request_sha256"] == expected_digest, "Request digest substitution")
    require(type(reply["witness"]) is int and reply["witness"] == expected_witness,
            "Wrong manufactured image witness")
    del pending[nonce]


def rejects(action):
    try:
        action()
    except ValueError:
        return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt_source", type=Path, help="Public tracked Python source, never data")
    args = parser.parse_args()
    source = args.prompt_source.resolve(strict=True)
    node = Path(shutil.which("node")).resolve(strict=True)
    prompt = prompt_from(source)
    image = manufactured_png()
    nonce = secrets.token_hex(16)
    request = {
        "nonce": nonce, "prompt": prompt, "image": base64.b64encode(image).decode("ascii"),
    }
    raw = json.dumps(request, separators=(",", ":"), sort_keys=True).encode()
    expected = image[0] + prompt.encode()[0] + len(image) + len(prompt.encode())
    receipt = {"request_keys": sorted(request), "prompt_sha256": digest(prompt.encode())}
    with tempfile.TemporaryDirectory(dir=ROOT, prefix="isolated-") as temp:
        base = Path(temp)
        private = base / "private"
        private.mkdir(mode=0o700)
        secret = private / "manufactured-key.json"
        fd = os.open(secret, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({nonce: [digest(raw), expected]}, stream)
        cwd = base / "empty-worker-directory"
        cwd.mkdir()
        probe = node_run(node, ROOT / "probe.cjs", (secret, source), cwd=cwd)
        require(probe.returncode == 0, "Permission probe failed")
        permissions = json.loads(probe.stdout)
        require(
            permissions == {"own": None, **dict.fromkeys(
                ("private", "repository", "module", "shell", "thread"), "ERR_ACCESS_DENIED"
            )},
            f"Worker escapes declared file/process capability: {permissions}",
        )
        receipt["permission_controls"] = permissions
        process = node_run(node, ROOT / "worker.cjs", request=raw, cwd=cwd)
        require(process.returncode == 0, f"Manufactured worker failed: {process.stderr!r}")
        reply = json.loads(process.stdout)
        pending = json.loads(secret.read_text(encoding="utf-8"))
        require(rejects(lambda: accept_reply({**reply, "request_sha256": "wrong"}, pending)),
                "Tampered request digest accepted")
        require(rejects(lambda: accept_reply({**reply, "nonce": "unknown"}, pending)),
                "Unknown nonce accepted")
        require(rejects(lambda: accept_reply({**reply, "witness": 0}, pending)),
                "Wrong witness accepted")
        require(rejects(lambda: accept_reply({**reply, "guest_sha256": "unknown"}, pending)),
                "Unknown evaluator accepted")
        accept_reply(reply, pending)
        require(rejects(lambda: accept_reply(reply, pending)), "Replay accepted")
        malicious_request = json.dumps({**request, "path": str(secret)}).encode()
        malformed = node_run(node, ROOT / "worker.cjs", request=malicious_request, cwd=cwd)
        require(malformed.returncode == 2 and not malformed.stdout, "Path field accepted")
        oversized = node_run(node, ROOT / "worker.cjs", request=b" " * 65537, cwd=cwd)
        require(oversized.returncode == 2 and not oversized.stdout, "Oversize input accepted")
        receipt.update({
            "tamper_and_replay_rejected": True,
            "unexpected_path_field_rejected": True,
            "oversize_request_rejected": True,
            "guest_sha256": reply["guest_sha256"],
            "manufactured_image_sha256": digest(image),
            "node_version": subprocess.check_output([node, "--version"], env=ENV).decode().strip(),
            "challenge_id_version": "opaque random 128-bit nonce",
            "node_binary_sha256": digest(node.read_bytes()),
            "worker_source_sha256": digest((ROOT / "worker.cjs").read_bytes()),
            "verified_source_sha256": digest(source.read_bytes()),
        })
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
