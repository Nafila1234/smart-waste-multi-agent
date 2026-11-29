"""Launch the SmartWaste AI demonstration from Google Colab."""

import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parents[1]
REQUIREMENTS_FILE = REPO_DIR / "requirements.txt"
APP_FILE = REPO_DIR / "app" / "main.py"

CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/"
    "download/cloudflared-linux-amd64"
)


def stop_previous_processes():
    """Stop earlier demonstration processes, if present."""
    subprocess.run(
        ["pkill", "-f", "[s]treamlit run app/main.py"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["pkill", "-f", "[c]loudflared tunnel"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def find_free_port(start=8501):
    """Return an available local port for Streamlit."""
    for port in range(start, start + 100):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue

    raise RuntimeError("Could not find an available port for Streamlit.")


def get_cloudflared():
    """Find Cloudflare Tunnel or download its Linux executable."""
    executable = shutil.which("cloudflared")
    if executable:
        return executable

    binary_path = Path("/content/cloudflared")
    request = urllib.request.Request(
        CLOUDFLARED_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )

    print("Downloading Cloudflare Tunnel...")
    with urllib.request.urlopen(request, timeout=120) as response:
        with binary_path.open("wb") as output:
            shutil.copyfileobj(response, output)

    binary_path.chmod(0o755)
    return str(binary_path)


def wait_for_streamlit(process, app_url, log_path, timeout_seconds=90):
    """Wait for Streamlit to accept connections, or report its startup log."""
    for _ in range(timeout_seconds):
        if process.poll() is not None:
            break

        try:
            with urllib.request.urlopen(app_url, timeout=2):
                return
        except Exception:
            time.sleep(1)

    recent_log = log_path.read_text(errors="ignore")
    raise RuntimeError(
        "Streamlit did not start successfully. Recent log output:\n"
        + recent_log[-5000:]
    )


def main():
    if not APP_FILE.is_file():
        raise FileNotFoundError(f"Streamlit app not found: {APP_FILE}")

    if not REQUIREMENTS_FILE.is_file():
        raise FileNotFoundError(
            f"Requirements file not found: {REQUIREMENTS_FILE}"
        )

    print("Installing project dependencies from requirements.txt...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(REQUIREMENTS_FILE),
        ],
        cwd=REPO_DIR,
        check=True,
    )

    stop_previous_processes()

    port = find_free_port()
    app_url = f"http://127.0.0.1:{port}"
    log_path = Path("/content/smartwaste-streamlit.log")

    print(f"Starting Streamlit on port {port}...")
    with log_path.open("w") as log_file:
        streamlit_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app/main.py",
                "--server.port",
                str(port),
                "--server.address",
                "0.0.0.0",
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=REPO_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

    tunnel_process = None

    try:
        wait_for_streamlit(
            streamlit_process,
            app_url,
            log_path,
        )

        cloudflared = get_cloudflared()

        print("\nStreamlit is running.")
        print("Starting the temporary Cloudflare public URL.")
        print("Keep this Colab cell running while using the demo.\n")

        # Run in the foreground so Colab displays the tunnel URL.
        tunnel_process = subprocess.Popen(
            [
                cloudflared,
                "tunnel",
                "--no-autoupdate",
                "--url",
                app_url,
            ],
            cwd=REPO_DIR,
        )
        tunnel_process.wait()

    except KeyboardInterrupt:
        print("\nStopping the demonstration.")

    finally:
        if tunnel_process is not None and tunnel_process.poll() is None:
            tunnel_process.terminate()

        if streamlit_process.poll() is None:
            streamlit_process.terminate()
            try:
                streamlit_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                streamlit_process.kill()


if __name__ == "__main__":
    main()
