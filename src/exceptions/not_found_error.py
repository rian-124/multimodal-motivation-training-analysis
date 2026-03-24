from src.exceptions.client_error import ClientError

class NotFoundError(ClientError):
    def __init__(self, message, status_code=404):
        super().__init__(message, status_code)
        self.name = "NotFoundError"