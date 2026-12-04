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


def local_names() -> list[str]:
    names = {"localhost", "127.0.0.1", socket.gethostname()}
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


def main():
    import sys
    ips = [n for n in local_names() if n[0].isdigit() and n != "127.0.0.1"]
    if "--app" in sys.argv:
        port = 8765
        for ip in ips:
            print(f"FallCam app: server address {ip}:{port}", flush=True)
        print(f"Console: http://localhost:{port}/console", flush=True)
        uvicorn.run("fallagent.server:app", host="0.0.0.0", port=port, log_level="warning")
        return
    cert, key = ensure_cert()
    for ip in ips:
        print(f"iPhone:  https://{ip}:{config.SERVER_PORT}/phone", flush=True)
    print(f"Console: https://localhost:{config.SERVER_PORT}/console", flush=True)
    uvicorn.run("fallagent.server:app", host="0.0.0.0", port=config.SERVER_PORT,
                ssl_certfile=cert, ssl_keyfile=key, log_level="warning")


if __name__ == "__main__":
    main()
