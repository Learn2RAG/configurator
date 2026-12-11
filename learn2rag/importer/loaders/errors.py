"""
errors.py

Description:
Error handling for source not available in loaders

Author: Kyrill Meyer
Version: 0.0.2
Institution: IFDT
Creation Date: August 31, 2026
Last Modified: December 11, 2026
"""

class LoaderAccessError(RuntimeError):
    """Raised when a loader cannot access its source or the data source is unusable."""

    def __init__(self, message: str, *args: object) -> None:
        super().__init__(message, *args)


class LoaderProcessingError(RuntimeError):
    """Raised when a loader failed although its source is still accessible.

    Examples: a broken console stream, a parser crash or a missing system dependency.
    Such errors mark the run as failed but must never lead to purging the loader's
    documents, because the source itself is still there.
    """

    def __init__(self, message: str, *args: object) -> None:
        super().__init__(message, *args)
