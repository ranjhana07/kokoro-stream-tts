"""HTTP sessions for talking to Ollama."""

from __future__ import annotations

import requests

LOCAL_HOSTS = ("://127.0.0.1", "://localhost", "://[::1]")


def local_session(url: str) -> requests.Session:
    """An HTTP session for Ollama. For a server on this machine, proxy settings from the
    environment or Windows are ignored: a proxy cannot reach 127.0.0.1 here, and sending local
    traffic to one silently left the app in offline mode."""
    session = requests.Session()
    if any(host in url for host in LOCAL_HOSTS):
        session.trust_env = False
    return session
