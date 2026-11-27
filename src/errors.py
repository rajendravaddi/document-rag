class AppError(Exception):
    """Safe, actionable message that can be displayed in the UI."""


class ConfigurationError(AppError, ValueError):
    """Invalid user configuration, safe to display."""


def public_error(error):
    if isinstance(error, AppError):
        return str(error)
    # Provider/DB exceptions can contain credentials, URLs, or document content.
    return "Operation failed. Check database connectivity, API credentials, model access, and quota, then retry."
