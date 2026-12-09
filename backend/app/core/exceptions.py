class AppException(Exception):
    """Base application exception."""

    def __init__(self,message: str = "An application error occurred",status_code: int = 500,error_code: str = "INTERNAL_ERROR",) -> None:
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        super().__init__(message)


class ResourceNotFoundException(AppException):
    """Raised when a requested resource does not exist."""

    def __init__(self,message: str = "Requested resource was not found",error_code: str = "RESOURCE_NOT_FOUND",) -> None:
        super().__init__(message=message, status_code=404, error_code=error_code)


class ServiceUnavailableException(AppException):
    """Raised when a downstream dependency (LLM, Qdrant, DB) is unavailable."""

    def __init__(self,message: str = "Required service is unavailable",error_code: str = "SERVICE_UNAVAILABLE",) -> None:
        super().__init__(message=message, status_code=503, error_code=error_code)