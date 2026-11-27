from __future__ import annotations

import hmac
import os

import streamlit as st

from anonymizer.login_limiter import (
    DEFAULT_BASE_DELAY,
    DEFAULT_MAX_DELAY,
    DEFAULT_MAX_FAILURES,
    LoginLimiter,
)

PASSWORD_ENV_VAR = "TEXT_ANONYMISER_PASSWORD"

_AUTH_FLAG = "ta_password_ok"


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_number(name: str, default: float) -> float:
    value = env_float(name, default)
    return value if value > 0 else default


_MAX_FAILURES = int(_env_number("TEXT_ANONYMISER_MAX_FAILURES", DEFAULT_MAX_FAILURES))
_LOCK_BASE = _env_number("TEXT_ANONYMISER_LOCKOUT_BASE", DEFAULT_BASE_DELAY)
_LOCK_MAX = max(_LOCK_BASE, _env_number("TEXT_ANONYMISER_LOCKOUT_MAX", DEFAULT_MAX_DELAY))

_CLIENT_LIMITER = LoginLimiter(_MAX_FAILURES, _LOCK_BASE, _LOCK_MAX)
_GLOBAL_LIMITER = LoginLimiter(_MAX_FAILURES * 4, _LOCK_BASE, _LOCK_MAX)
_GLOBAL_KEY = "*"


def _client_key() -> str:
    try:
        forwarded = st.context.headers.get("X-Forwarded-For", "")
        if isinstance(forwarded, str):
            hops = [h.strip() for h in forwarded.split(",") if h.strip()]
            if hops:
                return hops[-1]
        addr = getattr(st.context, "ip_address", None)
        if isinstance(addr, str) and addr:
            return addr
    except Exception:  # noqa: BLE001, S110 - no request context (bare mode)
        pass
    return "unknown"


def _format_wait(seconds: float) -> str:
    secs = max(1, int(seconds + 0.999))
    minutes, rest = divmod(secs, 60)
    return f"{minutes} min {rest} s" if minutes else f"{secs} s"


def check_password() -> bool:
    expected = os.environ.get(PASSWORD_ENV_VAR, "")
    if not expected:
        return True
    if st.session_state.get(_AUTH_FLAG):
        return True

    st.title("Text Anonymiser")
    submitted = st.text_input("Password", type="password")
    if submitted:
        client = _client_key()
        wait = max(
            _CLIENT_LIMITER.locked_for(client),
            _GLOBAL_LIMITER.locked_for(_GLOBAL_KEY),
        )
        if wait > 0:
            st.error(
                "Too many failed attempts. Try again in "
                f"{_format_wait(wait)}."
            )
            return False
        if hmac.compare_digest(
            submitted.encode("utf-8"), expected.encode("utf-8")
        ):
            _CLIENT_LIMITER.record_success(client)
            _GLOBAL_LIMITER.record_success(_GLOBAL_KEY)
            st.session_state[_AUTH_FLAG] = True
            return True
        locked = max(
            _CLIENT_LIMITER.record_failure(client),
            _GLOBAL_LIMITER.record_failure(_GLOBAL_KEY),
        )
        if locked > 0:
            st.error(
                "Too many failed attempts. Try again in "
                f"{_format_wait(locked)}."
            )
        else:
            st.error("Wrong password — try again.")
    return False


SOURCE_URL = "https://github.com/all-hands/text-anonymiser-demo"


def page_license_footer() -> None:
    st.markdown("---")
    st.markdown(
        '<p style="text-align:center;font-size:0.72rem;opacity:0.6;">'
        'Text Anonymiser &mdash; '
        'open-source software released under the&nbsp;'
        '<a href="https://www.gnu.org/licenses/agpl-3.0.en.html" target="_blank">'
        'GNU Affero General Public Licence v3 or later</a>'
        '&nbsp;&middot;&nbsp;'
        f'<a href="{SOURCE_URL}" target="_blank">Source code</a>'
        '</p>',
        unsafe_allow_html=True,
    )
