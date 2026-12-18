"""Independent benchmark client. Python 3.10+, standard library only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from time import monotonic
from urllib.request import Request, urlopen

TASKS = [
    "Write Python code for iterative Fibonacci including validation and 10 tests.",
    "Write Python code for a binary search including 10 tests.",
    "Write a Python merge sort with 10 tests.",
]


def request(args, prompt, stream):
    body = dict(model=args.model, messages=[dict(role="user", content=prompt)],
                temperature=0, max_tokens=256 if stream else 16, stream=stream)
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = Request(args.endpoint, data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    return urlopen(req, timeout=2400)


def check_cold(usage):
    if usage["prompt_tokens_details"]["cached_tokens"] != 0:
        raise ValueError("Cached input detected. Use a fresh cache namespace.")
    if usage["prompt_tokens"] <= 0:
        raise ValueError("Invalid input count")


def prefill(args):
    if args.mode == "retrieval":
        prompt = ("Remember these early project codes: cobalt is RY-6392, amber is AM-4571 and emerald is EM-8746.\n"
                  + " delta gamma alpha beta" * 65430
                  + "\nProject: cobalt\n" + "# review the source carefully\n" * 50
                  + "Return only the project code for cobalt.")
        expected = 262066
    else:
        if not args.corpus:
            raise ValueError("Supply a public source corpus using --corpus")
        text = args.corpus.read_text(encoding="utf-8")
        if len(text) < 320000:
            raise ValueError("Corpus needs at least 320,000 characters")
        prompt = ("Remember deployment cobalt uses the code RY-6392.\n" + text[:320000]
                  + "\nReturn only the deployment code for cobalt.")
        expected = 75785
    with request(args, prompt, False) as response:
        data = json.load(response)
    check_cold(data["usage"])
    n = data["usage"]["prompt_tokens"]
    ms = float(data["strix"]["prefill_ms"])
    if not math.isfinite(ms) or ms <= 0:
        raise ValueError("Invalid server prefill measurement")
    if data["choices"][0]["message"]["content"].strip() != "RY-6392":
        raise ValueError("Retrieval failed")
    print(json.dumps(dict(workload=args.mode, input_tokens=n, reference_length=n == expected,
                          prefill_ms=ms, tokens_per_second=n * 1000 / ms,
                          prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())))


def stream_one(args, prompt):
    events, reasoning, visible = [], [], []
    usage = None
    with request(args, prompt, True) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            chunk = line[5:].strip()
            if chunk == b"[DONE]":
                break
            data = json.loads(chunk)
            if "error" in data:
                raise ValueError("Server returned a stream error")
            usage = data.get("usage") or usage
            for choice in data.get("choices", []):
                delta = choice.get("delta", {})
                a = delta.get("reasoning_content") or ""
                b = delta.get("content") or ""
                if a or b:
                    events.append(monotonic())
                    reasoning.append(a)
                    visible.append(b)
        else:
            raise ValueError("Incomplete stream")
    if not usage or usage["completion_tokens"] != 256 or len(events) < 2:
        raise ValueError("Expected 256 generated tokens and at least two stream events")
    check_cold(usage)
    digest = hashlib.sha256(("".join(reasoning) + "".join(visible)).encode()).hexdigest()
    return events[0], events[-1], digest


def rate(rows):
    if max(x[0] for x in rows) >= min(x[1] for x in rows):
        raise ValueError("No common interval with all responses active")
    return 255 * len(rows) / (max(x[1] for x in rows) - min(x[0] for x in rows))


def decode(args):
    solo = [stream_one(args, task) for task in TASKS]
    result = {"solo_mean": mean(rate([row]) for row in solo),
              "output_sha256": [row[2] for row in solo]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for count in (2, 3):
            rows = list(pool.map(lambda p: stream_one(args, p), TASKS[:count]))
            if [row[2] for row in rows] != result["output_sha256"][:count]:
                raise ValueError("Concurrent output differs from solo output")
            result[f"aggregate_{count}"] = rate(rows)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["decode", "retrieval", "python"])
    parser.add_argument("--endpoint", required=True, help="Full chat completions URL")
    parser.add_argument("--model", required=True, help="Served model ID")
    parser.add_argument("--corpus", type=Path, help="Public text sent to the endpoint")
    args = parser.parse_args()
    if args.mode == "decode":
        decode(args)
    else:
        prefill(args)
