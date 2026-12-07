"""Start the server.

    cd project2 && ../.venv/bin/python -m fallagent --app   # for the FallCam iPhone app (plain local
                                                            # network, no certificate): port 8765
    cd project2 && ../.venv/bin/python -m fallagent         # HTTPS, for the iPhone web page

The iPhone web page needs HTTPS (Safari only allows camera and microphone there); the native app
(project2/ios/FallCam) does not, so --app is the simple path for the demo.

A local certificate is made with mkcert for this Mac's addresses (project2/runtime/certs/). Install
mkcert's root certificate on the iPhone once: AirDrop `mkcert -CAROOT`/rootCA.pem to the phone,
install the profile (Settings > General > VPN & Device Management), then enable full trust
(Settings > General > About > Certificate Trust Settings).
"""
import socket
import subprocess

import uvicorn

from . import config

CERTS = config.RUNTIME / "certs"


def bonjour_name() -> str | None:
    """This Mac's local network name (e.g. Aristotes-MacBook-Air.local): it works on an iPhone
    Personal Hotspot, which is IPv6-only on some carriers (its 192.0.0.x IPv4 addresses are
    private to each device and cannot reach another device)."""
    r = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True)
    name = r.stdout.strip()
    return f"{name}.local" if r.returncode == 0 and name else None


def local_names() -> list[str]:
    names = {"localhost", "127.0.0.1", socket.gethostname()}
    if bonjour_name():
        names.add(bonjour_name())
    for iface in ("en0", "en1", "bridge100"):
        ip = subprocess.run(["ipconfig", "getifaddr", iface], capture_output=True, text=True).stdout.strip()
        if ip:
            names.add(ip)
    return sorted(names)


def ensure_cert() -> tuple[str, str]:
    CERTS.mkdir(parents=True, exist_ok=True)
    cert, key = CERTS / "cert.pem", CERTS / "key.pem"
    names = local_names()
    stamp = CERTS / "names.txt"
    if not cert.exists() or not stamp.exists() or stamp.read_text() != ",".join(names):
        subprocess.run(["mkcert", "-cert-file", str(cert), "-key-file", str(key), *names], check=True)
        stamp.write_text(",".join(names))
    return str(cert), str(key)


def dual_stack_socket(port: int) -> socket.socket:
    """One socket for IPv6 and IPv4 (the iPhone hotspot can be IPv6-only; localhost may be IPv4)."""
    s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    s.bind(("::", port))
    return s


def serve(port: int, **ssl) -> None:
    cfg = uvicorn.Config("fallagent.server:app", port=port, log_level="warning", **ssl)
    uvicorn.Server(cfg).run(sockets=[dual_stack_socket(port)])


def main():
    import sys
    ips = [n for n in local_names() if n[0].isdigit() and n != "127.0.0.1"]
    if "--app" in sys.argv:
        port = 8765
        if bonjour_name():
            print(f"FallCam app: type  {bonjour_name()}:{port}   (works on the iPhone hotspot)", flush=True)
        for ip in ips:
            note = "   (not on an IPv6-only iPhone hotspot)" if ip.startswith("192.0.0.") else ""
            print(f"FallCam app: or    {ip}:{port}{note}", flush=True)
        print(f"Console: http://localhost:{port}/console", flush=True)
        serve(port)
        return
    cert, key = ensure_cert()
    for ip in ips:
        print(f"iPhone:  https://{ip}:{config.SERVER_PORT}/phone", flush=True)
    print(f"Console: https://localhost:{config.SERVER_PORT}/console", flush=True)
    serve(config.SERVER_PORT, ssl_certfile=cert, ssl_keyfile=key)


if __name__ == "__main__":
    main()
