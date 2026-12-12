#  Copyright (c) Prior Labs GmbH 2026.

"""Browser-based license acceptance for TabPFN.

Opens a browser to the PriorLabs login page so the user can accept the
license.  The resulting JWT is cached locally for subsequent runs.

No dependency on tabpfn-client.
"""

from __future__ import annotations

import http.server
import json
import logging
import os
import select
import socketserver
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING
from typing_extensions import assert_never

from tabpfn.errors import (
    LICENSE_ACCEPTANCE_HEADER,
    TabPFNError,
    TabPFNHuggingFaceGatedRepoError,
    TabPFNLicenseError,
)
from tabpfn.settings import settings

if TYPE_CHECKING:
    from typing import Literal

logger = logging.getLogger(__name__)

# In-process cache: tracks which HF repos have been confirmed this session.
# Short-circuits repeated calls within the same Python process.
_accepted_repos: set[str] = set()


class _AuthStep(Enum):
    """What the user still has to do in the browser."""

    # No usable API key: log in (or register), then accept the license.
    LOGIN = "login"
    # The API key is valid; only the license acceptance is missing.
    ACCEPT_LICENSE = "accept_license"


class _NoBrowserToken(Enum):
    """Why the browser flow produced no API key."""

    # TABPFN_NO_BROWSER is set, so the browser flow never ran.
    DISABLED = "disabled"
    # No interactive terminal, or the user aborted the flow.
    UNAVAILABLE = "unavailable"


def _browser_url(
    gui_url: str,
    step: _AuthStep,
    *,
    hf_repo_id: str,
    callback_url: str | None = None,
) -> str:
    """Return the web app page that completes ``step``."""
    match step:
        case _AuthStep.LOGIN:
            path = "login"
        case _AuthStep.ACCEPT_LICENSE:
            path = "accept-license"
        case _:
            assert_never(step)
    url = f"{gui_url}/{path}?hf_repo_id={urllib.parse.quote(hf_repo_id)}"
    return f"{url}&callback={callback_url}" if callback_url else url


# ---------------------------------------------------------------------------
# Environment detection
# ---------------------------------------------------------------------------


def _has_display() -> bool:
    """Heuristic: is a graphical display likely available for opening a browser?

    Returns ``True`` when it is reasonable to call :func:`webbrowser.open`.
    """
    if sys.platform == "win32":
        return True
    if sys.platform == "darwin":
        # macOS has a display unless we are in a pure SSH session
        # without X forwarding.
        return not (os.environ.get("SSH_CONNECTION") and not os.environ.get("DISPLAY"))
    # Linux / other Unix: require X11 or Wayland.
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


# ---------------------------------------------------------------------------
# Token cache helpers
# ---------------------------------------------------------------------------

_CACHE_DIR = Path.home() / ".cache" / "tabpfn"
_TOKEN_FILE = _CACHE_DIR / "auth_token"

# tabpfn-client stores its token here — we read it as a fallback.
_CLIENT_TOKEN_FILE = Path.home() / ".tabpfn" / "token"


def get_cached_token() -> str | None:
    """Return a cached token.

    Checks (in priority order):

    1. ``TABPFN_TOKEN`` environment variable
    2. ``~/.cache/tabpfn/auth_token``
    3. ``~/.tabpfn/token`` (tabpfn-client's cache)
    """
    env_token = os.environ.get("TABPFN_TOKEN")
    if env_token:
        return env_token.strip() or None

    for path in (_TOKEN_FILE, _CLIENT_TOKEN_FILE):
        if path.is_file():
            token = path.read_text().strip()
            if len(token) > 0:
                return token

    return None


def save_token(token: str) -> None:
    """Persist *token* to ``~/.cache/tabpfn/auth_token``."""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _TOKEN_FILE.write_text(token)
    logger.debug("Token saved to %s", _TOKEN_FILE)


def delete_cached_token() -> None:
    """Remove the cached token file (if it exists)."""
    _TOKEN_FILE.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Token verification
# ---------------------------------------------------------------------------


def verify_token(token: str, api_url: str) -> bool | None:
    """Verify *token* against the PriorLabs API.

    Returns:
    -------
    True
        Token is valid.
    False
        Token is invalid / expired (server returned 401/403).
    None
        Server is unreachable — cannot verify.
    """
    url = f"{api_url.rstrip('/')}/protected/"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310
            return resp.status == 200
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return False
        logger.warning("Unexpected HTTP %s from token verification endpoint", exc.code)
        return None
    except Exception:
        logger.error("Token verification endpoint unreachable", exc_info=True)
        return None


# ---------------------------------------------------------------------------
# HuggingFace model metadata
# ---------------------------------------------------------------------------


def _get_license_name(hf_repo_id: str) -> str:
    """Fetch the license_name from the HuggingFace API for a Prior-Labs repo.

    Uses the user's cached HuggingFace token (``HF_TOKEN`` env var or
    ``huggingface-cli login``) so gated repos resolve correctly. Raises
    :class:`TabPFNLicenseError` if the user has no HF access to the repo,
    the request fails, or the model card has no ``license_name``.
    """
    from huggingface_hub import get_token  # noqa: PLC0415

    url = f"https://huggingface.co/api/models/Prior-Labs/{hf_repo_id}"
    headers = {}
    token = get_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310
            data = json.loads(resp.read())
    except Exception as exc:
        raise TabPFNHuggingFaceGatedRepoError(f"Prior-Labs/{hf_repo_id}") from exc
    license_name = data.get("cardData", {}).get("license_name")
    if not license_name:
        raise TabPFNError(
            f"HuggingFace model card for Prior-Labs/{hf_repo_id} is missing "
            f"cardData.license_name. This is a server-side misconfiguration of "
            f"the model card; please report it to support@priorlabs.ai."
        )
    return license_name


# ---------------------------------------------------------------------------
# License acceptance check
# ---------------------------------------------------------------------------


def check_license_accepted(token: str, api_url: str, version: str) -> bool | None:
    """Check whether the user has accepted the TabPFN license.

    Returns:
    -------
    True
        License has been accepted.
    False
        License has not been accepted (or token invalid).
    None
        Server is unreachable — cannot verify.
    """
    encoded_version = urllib.parse.quote(version)
    url = f"{api_url.rstrip('/')}/account/license/?version={encoded_version}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310
            data = json.loads(resp.read())
            return data.get("accepted", False)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return False
        logger.warning("Unexpected HTTP %s from license check endpoint", exc.code)
        return None
    except Exception:
        logger.debug("License check endpoint unreachable", exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Terminal helpers (headless-interactive flow)
# ---------------------------------------------------------------------------


def _copy_osc52(text: str) -> None:
    """Copy *text* to the system clipboard via the OSC 52 terminal escape.

    Works over SSH when the terminal emulator supports it (iTerm2, kitty,
    Windows Terminal, most modern terminals).
    """
    import base64  # noqa: PLC0415

    encoded = base64.b64encode(text.encode()).decode()
    sys.stdout.write(f"\033]52;c;{encoded}\a")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Browser login flow
# ---------------------------------------------------------------------------


def _create_callback_server(
    gui_url: str,
    auth_event: threading.Event,
    received_token: list[str | None],
) -> tuple[socketserver.TCPServer, int]:
    """Create a TCP server on an ephemeral port to receive the login callback.

    Returns ``(httpd, port)``.
    """

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            query = urllib.parse.parse_qs(parsed.query)
            if "token" in query:
                received_token[0] = query["token"][0]

            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()

            page_style = (
                "<style>"
                "*{margin:0;padding:0;box-sizing:border-box}"
                "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',"
                "Roboto,Helvetica,Arial,sans-serif;background:#f3f4f6;"
                "color:#101075;display:flex;align-items:center;"
                "justify-content:center;min-height:100vh;"
                "-webkit-font-smoothing:antialiased}"
                ".card{background:#fff;border-radius:12px;padding:48px 40px;"
                "max-width:440px;width:90%;text-align:center;"
                "box-shadow:0 1px 3px rgba(0,0,0,.08)}"
                "h2{font-size:1.4rem;margin-bottom:12px}"
                "p{color:#6b7280;font-size:.95rem;line-height:1.6;"
                "margin-top:8px}"
                "a{color:#4d65ff;text-decoration:none}"
                "a:hover{text-decoration:underline}"
                ".logo{font-weight:700;font-size:1.1rem;letter-spacing:-.02em;"
                "color:#101075;margin-bottom:24px}"
                ".check{font-size:2.4rem;margin-bottom:16px}"
                ".warn{font-size:2.4rem;margin-bottom:16px}"
                "</style>"
            )

            if received_token[0] is not None:
                html = (
                    "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                    "<meta name='viewport' content='width=device-width,"
                    "initial-scale=1'><title>Prior Labs</title>"
                    f"{page_style}</head><body><div class='card'>"
                    "<div class='logo'>Prior Labs</div>"
                    "<div class='check'>&#10003;</div>"
                    "<h2>Login successful</h2>"
                    "<p>You can close this tab and return to your terminal.</p>"
                    "</div>"
                    "<script>window.location.href="
                    f'"{gui_url}/redirect-success";</script>'
                    "</body></html>"
                )
                self.wfile.write(html.encode())
                auth_event.set()
            else:
                html = (
                    "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                    "<meta name='viewport' content='width=device-width,"
                    "initial-scale=1'><title>Prior Labs</title>"
                    f"{page_style}</head><body><div class='card'>"
                    "<div class='logo'>Prior Labs</div>"
                    "<div class='warn'>&#9888;</div>"
                    "<h2>No API key received</h2>"
                    "<p>Please paste your API key in the terminal, or visit "
                    f'<a href="{gui_url}/account">{gui_url}/account</a> '
                    "to copy your API Key.</p>"
                    "</div></body></html>"
                )
                self.wfile.write(html.encode())

        def log_message(self, format: str, *args: object) -> None:
            pass  # silence request logs

    httpd = socketserver.TCPServer(("", 0), _CallbackHandler)
    port = httpd.server_address[1]
    return httpd, port


def _serve_until_event(
    httpd: socketserver.TCPServer, auth_event: threading.Event
) -> None:
    """Handle HTTP requests until *auth_event* is set.

    Meant to run in a daemon thread.
    """
    httpd.timeout = 0.5
    while not auth_event.is_set():
        try:
            httpd.handle_request()
        except Exception:  # noqa: BLE001
            break


def _consume_windows_char(ch: str, chars: list[str]) -> tuple[bool, str | None]:
    """Process one console character; return ``(done, token)``."""
    if ch == "\x03":  # Ctrl+C
        sys.stdout.write("\n")
        sys.stdout.flush()
        raise KeyboardInterrupt
    if ch in ("\x04", "\x1a") and not chars:  # Ctrl+D / Ctrl+Z EOF
        sys.stdout.write("\n")
        sys.stdout.flush()
        return True, None
    if ch in ("\r", "\n"):
        sys.stdout.write("\n")
        sys.stdout.flush()
        token = "".join(chars).strip()
        chars.clear()
        if token:
            return True, token
        sys.stdout.write("API key (or press Enter to keep waiting): ")
        sys.stdout.flush()
        return False, None
    if ch in ("\x08", "\x7f"):  # Backspace
        if chars:
            chars.pop()
            sys.stdout.write("\b \b")
            sys.stdout.flush()
        return False, None

    chars.append(ch)
    sys.stdout.write(ch)
    sys.stdout.flush()
    return False, None


def _next_key_is_special() -> bool:
    """Return whether the next console key press is an arrow or function key."""
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    class _KeyEvent(ctypes.Structure):
        _fields_ = (
            ("key_down", wintypes.BOOL),
            ("repeat", wintypes.WORD),
            ("virtual_key", wintypes.WORD),
            ("scan_code", wintypes.WORD),
            ("char", wintypes.WCHAR),
            ("control_keys", wintypes.DWORD),
        )

    class _Event(ctypes.Union):
        _fields_ = (("key", _KeyEvent), ("pad", ctypes.c_byte * 16))

    class _InputRecord(ctypes.Structure):
        _fields_ = (("event_type", wintypes.WORD), ("event", _Event))

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    kernel32.GetStdHandle.restype = wintypes.HANDLE
    handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
    records = (_InputRecord * 32)()
    count = wintypes.DWORD()
    if not kernel32.PeekConsoleInputW(handle, records, 32, ctypes.byref(count)):
        return False
    pressed = [
        (record.event.key.char, record.event.key.virtual_key)
        for record in records[: count.value]
        if record.event_type == 1 and record.event.key.key_down  # KEY_EVENT
    ]
    return _first_readable_key_is_extended(pressed)


# Virtual-key codes that the CRT maps to a prefix plus scan code: PgUp, PgDn,
# End, Home, arrows, Insert, Delete and F1-F12.
_CRT_EXTENDED_VIRTUAL_KEYS = (
    frozenset(range(0x21, 0x29)) | {0x2D, 0x2E} | set(range(0x70, 0x7C))
)


def _first_readable_key_is_extended(pressed: list[tuple[str, int]]) -> bool:
    """Return whether ``getwch`` would return an extended-key prefix first.

    *pressed* lists the queued key-down events as ``(char, virtual_key)``.
    ``getwch`` silently skips null-character keys that have no extended-key
    mapping (modifiers, media keys), so only the first key it would return
    counts.
    """
    for char, virtual_key in pressed:
        if char != "\x00":
            return False
        if virtual_key in _CRT_EXTENDED_VIRTUAL_KEYS:
            return True
    return False


def _poll_for_token_windows(
    auth_event: threading.Event, received_token: list[str | None]
) -> str | None:
    """Poll the Windows console for a pasted API key until *auth_event* is set."""
    if sys.platform != "win32":
        return None

    import msvcrt  # noqa: PLC0415

    chars: list[str] = []
    while not auth_event.is_set():
        if not msvcrt.kbhit():
            auth_event.wait(0.05)
            continue

        # The CRT returns a special key as a prefix plus a scan code held in an
        # internal buffer that kbhit() cannot see. The character "a-grave" also
        # equals the prefix "\xe0", so classify the key before reading it.
        special = _next_key_is_special()
        ch = msvcrt.getwch()
        if ch == "\x00" or (special and ch == "\xe0"):
            msvcrt.getwch()  # Discard the scan code.
            continue

        done, token = _consume_windows_char(ch, chars)
        if done:
            return token

    return received_token[0]


def _poll_for_token(
    auth_event: threading.Event, received_token: list[str | None]
) -> str | None:
    """Read token from stdin or wait for browser callback, whichever comes first."""
    sys.stdout.write("API key (or press Enter to keep waiting): ")
    sys.stdout.flush()
    if sys.platform == "win32":
        return _poll_for_token_windows(auth_event, received_token)

    while not auth_event.is_set():
        ready, _, _ = select.select([sys.stdin], [], [], 0.5)
        if not ready:
            continue
        line = sys.stdin.readline()
        if not line:  # EOF
            return None
        token = line.strip()
        if token:
            return token
        sys.stdout.write("API key (or press Enter to keep waiting): ")
        sys.stdout.flush()
    return received_token[0]


def _headless_interactive_login(gui_url: str, *, hf_repo_id: str) -> str | None:
    """Token acquisition for headless but interactive environments (e.g. SSH).

    Shows the login URL, offers single-keypress clipboard copy via OSC 52,
    and waits for the user to paste a token.

    Returns the JWT on success, or ``None`` on abort / EOF.
    """
    login_url = _browser_url(gui_url, _AuthStep.LOGIN, hf_repo_id=hf_repo_id)

    print(  # noqa: T201
        f"\n{LICENSE_ACCEPTANCE_HEADER}"
        "\nNo display detected. Open this URL in a browser on another device:\n"
        f"\n  {login_url}\n"
        f"\nAfter logging in, accept the license on the Licenses tab,\n"
        f"then copy your API Key from\n"
        f"  {gui_url}/account\n"
    )

    try:
        import termios  # noqa: PLC0415
    except ImportError:
        termios = None  # type: ignore[assignment]

    if termios is not None:
        return _headless_cbreak_loop(login_url)

    # Fallback when termios is unavailable (shouldn't happen on Unix,
    # but be safe).
    return _headless_readline_loop(login_url)


def _read_token_cbreak(first_char: str) -> str | None:
    """Read token characters in cbreak mode, echoing manually.

    *first_char* is the character that was already read (and not ``c``).
    Returns the completed token string, or ``None`` on EOF / Ctrl+C.
    """
    chars = [first_char]
    sys.stdout.write(first_char)
    sys.stdout.flush()
    while True:
        ch = sys.stdin.read(1)
        if not ch or ch == "\x03":
            sys.stdout.write("\n")
            return None
        if ch in ("\r", "\n"):
            sys.stdout.write("\n")
            sys.stdout.flush()
            return "".join(chars).strip() or None
        if ch in ("\x7f", "\x08"):  # Backspace / Delete
            if chars:
                chars.pop()
                sys.stdout.write("\b \b")
                sys.stdout.flush()
            continue
        chars.append(ch)
        sys.stdout.write(ch)
        sys.stdout.flush()


def _headless_cbreak_loop(login_url: str) -> str | None:
    """Headless input loop using cbreak mode (single-keypress, no Enter)."""
    import termios  # noqa: PLC0415
    import tty  # noqa: PLC0415

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            sys.stdout.write(
                "  [c] Copy URL to clipboard    Paste your API key to continue\n\n> "
            )
            sys.stdout.flush()

            ch = sys.stdin.read(1)
            if not ch or ch == "\x03":  # EOF / Ctrl+C
                sys.stdout.write("\n")
                return None
            # Safe to intercept 'c': JWTs always start with 'ey' (base64 of '{')
            if ch in ("c", "C"):
                _copy_osc52(login_url)
                sys.stdout.write("\r> \u2713 Copied to clipboard\n\n")
                sys.stdout.flush()
                continue

            token = _read_token_cbreak(ch)
            if token:
                return token
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        return None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _headless_readline_loop(login_url: str) -> str | None:
    """Headless input loop using readline (Enter required, termios unavailable)."""
    try:
        while True:
            sys.stdout.write(
                "  Type [c]+Enter to copy URL, or paste your API key:\n\n> "
            )
            sys.stdout.flush()
            line = sys.stdin.readline()
            if not line:
                return None
            text = line.strip()
            if text.lower() == "c":
                _copy_osc52(login_url)
                sys.stdout.write("\u2713 Copied to clipboard\n\n")
                sys.stdout.flush()
                continue
            if text:
                return text
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        return None


def try_browser_login(
    gui_url: str,
    *,
    hf_repo_id: str,
    step: _AuthStep,
) -> str | None:
    """Obtain a token via browser callback and/or manual paste concurrently.

    Chooses the right strategy based on the environment:

    * **Non-interactive** (no TTY): returns ``None`` immediately.
    * **Headless interactive** (TTY but no display): shows the URL and waits
      for the user to paste a token.
    * **Graphical** (TTY + display): opens the browser and runs a local
      callback server alongside a paste prompt.

    Returns the JWT on success, or ``None`` on failure / non-TTY environments.
    """
    if not sys.stdin.isatty():
        return None

    if not _has_display():
        match step:
            case _AuthStep.LOGIN:
                return _headless_interactive_login(gui_url, hf_repo_id=hf_repo_id)
            case _AuthStep.ACCEPT_LICENSE:
                # The key is already set, so there is nothing to paste; the
                # caller's error links to the acceptance page instead.
                return None
            case _:
                assert_never(step)

    auth_event = threading.Event()
    received_token: list[str | None] = [None]

    # --- callback server ---
    try:
        httpd, port = _create_callback_server(gui_url, auth_event, received_token)
    except Exception:
        logger.debug("Could not create callback server", exc_info=True)
        return None

    login_url = _browser_url(
        gui_url,
        step,
        hf_repo_id=hf_repo_id,
        callback_url=f"http://localhost:{port}",
    )

    server_thread = threading.Thread(
        target=_serve_until_event, args=(httpd, auth_event), daemon=True
    )
    server_thread.start()

    # --- open browser ---
    webbrowser.open(login_url)

    # --- print unified instructions ---
    match step:
        case _AuthStep.LOGIN:
            instructions = (
                "\nOpening your browser to complete login/registration…\n"
                f"\n  {login_url}\n"
                "\nWaiting for login to complete…\n"
                "\nHaving trouble? You can also authenticate manually:\n"
                f"  1. Open {gui_url}/account in a browser"
                " (log in or register if needed)\n"
                f"  2. Accept the license at {gui_url}/account/licenses\n"
                "  3. Copy your API Key\n"
                "  4. Paste the API key below\n"
            )
        case _AuthStep.ACCEPT_LICENSE:
            instructions = (
                "\nYour API key is valid; only the license acceptance is missing."
                "\nOpening your browser to accept it…\n"
                f"\n  {login_url}\n"
                "\nWaiting for acceptance to complete…\n"
                "\nHaving trouble? Accept the license at the link above,"
                " then paste your API key below.\n"
            )
        case _:
            assert_never(step)
    print(  # noqa: T201
        f"\n{LICENSE_ACCEPTANCE_HEADER}{instructions}"
    )

    # --- main thread: poll stdin while waiting for callback ---
    try:
        token = _poll_for_token(auth_event, received_token)
    except KeyboardInterrupt:
        token = None

    httpd.server_close()
    return token


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def ensure_license_accepted(hf_repo_id: str) -> Literal[True]:  # noqa: C901, PLR0912
    """Ensure the user has accepted the TabPFN license.

    Checks for a cached token, verifies it, and falls back to browser login
    if needed.

    Returns ``True`` on success.

    Raises:
    ------
    TabPFNLicenseError
        If the license cannot be accepted (no browser, server unreachable
        without cached token, etc.).
    """
    # In-process cache: skip API call if already confirmed this session.
    if hf_repo_id in _accepted_repos:
        return True

    gui_url = settings.tabpfn.auth_gui_url
    api_url = settings.tabpfn.auth_api_url

    license_version = _get_license_name(hf_repo_id)
    step = _AuthStep.LOGIN

    token = get_cached_token()
    if token is not None:
        status = verify_token(token, api_url)
        if status is True:
            # Token is valid — now check license acceptance.
            license_status = check_license_accepted(token, api_url, license_version)
            if license_status is True:
                save_token(token)
                _accepted_repos.add(hf_repo_id)
                return True
            if license_status is None:
                raise TabPFNLicenseError(
                    "Could not reach the license server to verify acceptance.\n\n"
                    "Please check your internet connection and try again."
                )
            # license_status is False: the key works, only acceptance is missing.
            step = _AuthStep.ACCEPT_LICENSE
            logger.info(
                "Token valid but license not accepted; opening browser for acceptance.",
            )
        elif status is None:
            raise TabPFNLicenseError(
                "Could not reach the license server to verify your token.\n\n"
                "Please check your internet connection and try again."
            )
        else:
            # status is False — invalid/expired token.
            logger.info("Cached token is invalid; deleting and re-authenticating.")
            delete_cached_token()

    no_browser = os.environ.get("TABPFN_NO_BROWSER", "").strip()
    browser_result: str | _NoBrowserToken
    if no_browser and no_browser not in ("0", "false", "no", "off"):
        browser_result = _NoBrowserToken.DISABLED
    else:
        browser_result = (
            try_browser_login(gui_url, hf_repo_id=hf_repo_id, step=step)
            or _NoBrowserToken.UNAVAILABLE
        )

    match step, browser_result:
        case _, str() as token:
            pass
        case _AuthStep.ACCEPT_LICENSE, _NoBrowserToken():
            raise _license_not_accepted_error(gui_url, hf_repo_id)
        case _AuthStep.LOGIN, _NoBrowserToken.DISABLED:
            raise TabPFNLicenseError(
                f"{LICENSE_ACCEPTANCE_HEADER}\n"
                "Browser login is disabled (TABPFN_NO_BROWSER is set).\n\n"
                "Set the TABPFN_TOKEN environment variable with a valid API key\n"
                "obtained from https://ux.priorlabs.ai"
            )
        case _AuthStep.LOGIN, _NoBrowserToken.UNAVAILABLE:
            raise TabPFNLicenseError(
                f"{LICENSE_ACCEPTANCE_HEADER}\n"
                "There is no interactive terminal available.\n\n"
                "To authenticate in a non-interactive environment:\n"
                f"  1. Open {gui_url} in a browser and log in (or register)\n"
                f"  2. Accept the license on the Licenses tab\n"
                f"  3. Copy your API Key from {gui_url}/account\n"
                "  4. Set the environment variable:"
                ' export TABPFN_TOKEN="<your-api-key>"\n'
                "     or in Python (before calling .fit()):"
                ' import os; os.environ["TABPFN_TOKEN"] = "<your-api-key>"'
            )
        case _:
            assert_never((step, browser_result))

    # Verify the token we just received from the browser.
    status = verify_token(token, api_url)
    if status is False:
        raise TabPFNLicenseError(
            "The API key received from the browser login was rejected by the\n"
            "server.  Please try again or contact support@priorlabs.ai"
        )

    # Token is valid (status is True or None/unreachable — save it regardless).
    save_token(token)

    license_status = check_license_accepted(token, api_url, license_version)
    if license_status is True:
        # The browser may be signed in to another account than the valid key
        # we started with. A TABPFN_TOKEN key outranks the one just saved, so
        # without this check every later run would reopen the browser. Only
        # the acceptance step had a verified key; after a login, a leftover
        # key is just invalid, not another account.
        next_run_token = get_cached_token()
        if (
            step is _AuthStep.ACCEPT_LICENSE
            and next_run_token is not None
            and next_run_token != token
            and check_license_accepted(next_run_token, api_url, license_version)
            is False
        ):
            raise _different_account_error(gui_url, hf_repo_id)
        print("License accepted — API key cached for future sessions.\n")  # noqa: T201
        _accepted_repos.add(hf_repo_id)
        return True
    if license_status is None:
        raise TabPFNLicenseError(
            "Could not reach the license server to verify acceptance.\n\n"
            "Please check your internet connection and try again."
        )
    # license_status is False
    raise _license_not_accepted_error(gui_url, hf_repo_id)


def _license_not_accepted_error(gui_url: str, hf_repo_id: str) -> TabPFNLicenseError:
    accept_url = _browser_url(gui_url, _AuthStep.ACCEPT_LICENSE, hf_repo_id=hf_repo_id)
    return TabPFNLicenseError(
        f"You are logged in, but the license for {hf_repo_id} has not been\n"
        "accepted for your account yet. Accept it once at\n\n"
        f"  {accept_url}\n\n"
        "then try again."
    )


def _different_account_error(gui_url: str, hf_repo_id: str) -> TabPFNLicenseError:
    accept_url = _browser_url(gui_url, _AuthStep.ACCEPT_LICENSE, hf_repo_id=hf_repo_id)
    return TabPFNLicenseError(
        f"The license for {hf_repo_id} was accepted in the browser for a\n"
        "different account than the one your TABPFN_TOKEN key belongs to.\n"
        "Sign in to the browser with that key's account and accept it at\n\n"
        f"  {accept_url}\n\n"
        "then try again."
    )
