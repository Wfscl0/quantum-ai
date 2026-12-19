class CheckmateSimError(Exception):
    """Base simulator error."""


class InvalidActionError(CheckmateSimError):
    """Raised internally when an action cannot be applied."""
