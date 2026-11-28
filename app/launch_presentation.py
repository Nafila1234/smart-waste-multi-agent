"""Launch the SmartWaste AI demo in Google Colab with a Cloudflare tunnel."""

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


def stop_processes():
    """Stop previous instances of this app and its tunnel, if any."""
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


def get_free_port(start=8501):
    """Find an available localhost port."""
    for port in range(start, start + 100):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("Could not find a free port for Streamlit.")


def get_cloudflared():
    """Find Cloudflare Tunnel or download its Linux executable."""
    installed = shutil.which("cloudflared")
    if installed:
        return installed

    binary = Path("/content/cloudflared")
    print("Downloading Cloudflare Tunnel...")

    request = urllib.request.Request(
        CLOUDFLARED_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        with binary.open("wb") as output:
            shutil.copyfileobj(response, output)

    binary.chmod(0o755)
    return str(binary)


def wait_for_streamlit(process, url, log_path, timeout=90):
    """Wait until Streamlit responds or report its startup log."""
    for _ in range(timeout):
        if process.poll() is not None:
            break

        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except Exception:
            time.sleep(1)

    log_text = log_path.read_text(errors="ignore")
    raise RuntimeError(
        "Streamlit did not start successfully. Recent log output:\n"
        + log_text[-5000:]
    )


def main():
    if not APP_FILE.exists():
        raise FileNotFoundError(f"Streamlit app not found: {APP_FILE}")

    if not REQUIREMENTS_FILE.exists():
        raise FileNotFoundError(
            f"Dependency file not found: {REQUIREMENTS_FILE}"
        )

    # Install every project dependency, including streamlit-folium.
    print("Installing dependencies from requirements.txt...")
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

    stop_processes()

    port = get_free_port()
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

    try:
        wait_for_streamlit(
            streamlit_process,
            app_url,
            log_path,
        )

        cloudflared = get_cloudflared()

        print("\nStreamlit is running.")
        print("Starting the temporary public Cloudflare URL...")
        print("Keep this Colab cell running while using the demo.\n")

        # This intentionally remains in the foreground so Colab displays
        # the temporary trycloudflare.com URL.
        subprocess.run(
            [
                cloudflared,
                "tunnel",
                "--no-autoupdate",
                "--url",
                app_url,
            ],
            cwd=REPO_DIR,
            check=False,
        )

    except KeyboardInterrupt:
        print("\nStopping the presentation demo.")

    finally:
        if streamlit_process.poll() is None:
            streamlit_process.terminate()
            try:
                streamlit_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                streamlit_process.kill()


if __name__ == "__main__":
    main()
