"""Demo access-code authentication for the Streamlit application."""

import hmac

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


AUTHENTICATED_KEY = "demo_access_authenticated"
ACCESS_CODE_INPUT_KEY = "demo_access_code_input"
ACCESS_ERROR_KEY = "demo_access_error"
LOGOUT_BUTTON_KEY = "demo_access_logout"


def get_configured_access_code():
    """Return the configured demo code, or None when it is unavailable."""
    try:
        access_code = st.secrets.get("DEMO_ACCESS_CODE")
    except StreamlitSecretNotFoundError:
        return None

    if not isinstance(access_code, str) or not access_code:
        return None
    return access_code


def validate_access_code(entered_code, configured_code):
    """Compare access codes without exposing the configured value."""
    if (
        not isinstance(entered_code, str)
        or not isinstance(configured_code, str)
        or not configured_code
    ):
        return False
    return hmac.compare_digest(
        entered_code.encode("utf-8"),
        configured_code.encode("utf-8"),
    )


def _submit_access_code():
    configured_code = get_configured_access_code()
    entered_code = st.session_state.get(ACCESS_CODE_INPUT_KEY, "")

    if validate_access_code(entered_code, configured_code):
        st.session_state[AUTHENTICATED_KEY] = True
        st.session_state.pop(ACCESS_ERROR_KEY, None)
    elif configured_code is None:
        st.session_state[ACCESS_ERROR_KEY] = (
            "Demo access is unavailable. Please contact the app administrator."
        )
    else:
        st.session_state[ACCESS_ERROR_KEY] = "Invalid access code."

    st.session_state.pop(ACCESS_CODE_INPUT_KEY, None)


def logout():
    """Clear demo authentication without disturbing the application's state."""
    st.session_state.pop(AUTHENTICATED_KEY, None)
    st.session_state.pop(ACCESS_CODE_INPUT_KEY, None)
    st.session_state.pop(ACCESS_ERROR_KEY, None)


def render_access_gate():
    """Render the access screen and report whether the app may continue."""
    if st.session_state.get(AUTHENTICATED_KEY) is True:
        return True

    st.title("CareerMate AI")
    st.subheader("Demo access")

    if get_configured_access_code() is None:
        st.error(
            "Demo access is not configured. Please contact the app administrator."
        )
        return False

    with st.form("demo_access_form"):
        st.text_input(
            "Access code",
            type="password",
            key=ACCESS_CODE_INPUT_KEY,
        )
        st.form_submit_button(
            "Unlock",
            key="demo_access_submit",
            on_click=_submit_access_code,
        )

    error_message = st.session_state.get(ACCESS_ERROR_KEY)
    if error_message:
        st.error(error_message)

    return st.session_state.get(AUTHENTICATED_KEY) is True
