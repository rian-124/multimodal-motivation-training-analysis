from src.exceptions.client_error import ClientError

class InvariantError(ClientError):
    def __init__(self, message):
        super().__init__(message)
        self.name = "InvariantError"