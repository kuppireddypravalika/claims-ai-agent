from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request


class OllamaClient:
    def __init__(self, model: str, base_url: str, timeout_seconds: int = 200) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def chat_json(self, system_prompt: str, user_prompt: str) -> dict:
        payload = {
            "model": self.model,
            "format": "json",
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": 0},
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
                content = body.get("message", {}).get("content", "{}")
                return json.loads(content)
        except socket.timeout as exc:
            raise RuntimeError("Ollama call failed: timed out") from exc
        except TimeoutError as exc:
            raise RuntimeError("Ollama call failed: timed out") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama call failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Ollama call failed: invalid JSON response: {exc}") from exc