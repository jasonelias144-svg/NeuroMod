"""One budgeted two-choice inference to a local llama.cpp process. No hosted API."""
import json
import sys
import urllib.request

port, model, max_tokens, milliseconds = sys.argv[1:]
payload = {
    "model": model, "messages": [{"role": "user", "content": sys.stdin.read()}],
    "grammar": 'root ::= "A" | "B"', "seed": 17, "temperature": 0,
    "max_tokens": min(4, int(max_tokens)), "stream": False,
}
req = urllib.request.Request(f"http://127.0.0.1:{int(port)}/v1/chat/completions",
                             data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(req, timeout=int(milliseconds) / 1000) as response:
    result = json.load(response)
choice = result["choices"][0]["message"]["content"].strip()
tokens = result["usage"]["completion_tokens"]
if result["model"] != model or choice not in ("A", "B") or not 0 < tokens <= payload["max_tokens"]:
    raise ValueError("Invalid model identity, choice or token count")
print(result["model"], choice, tokens, sep="\t")
