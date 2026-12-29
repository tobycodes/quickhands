"""A stand-in for `quickhands-transcribe --serve`: speaks its stdin/stdout protocol without loading a model.

Each request is answered with the sample count and the first sample, so a test can tell the audio arrived whole.
Usage: fake_transcriber.py [--no-ready] [--die-after N]
"""
import json
import sys


def main():
    args = sys.argv[1:]
    if "--no-ready" in args:
        print("could not load the models", file=sys.stderr, flush=True)
        sys.exit(1)
    die_after = int(args[args.index("--die-after") + 1]) if "--die-after" in args else None

    print("READY", flush=True)
    answered = 0
    while header := sys.stdin.buffer.readline():
        if answered == die_after:
            sys.exit(3)
        _, request_id, count = header.decode().split()
        audio = sys.stdin.buffer.read(int(count) * 2)
        first = int.from_bytes(audio[:2], "little", signed=True) if audio else None
        text = f"{int(count)} samples, first {first}"
        print(json.dumps({"id": int(request_id), "text": text, "confidence": 0.99, "ms": 1}), flush=True)
        answered += 1


if __name__ == "__main__":
    main()
