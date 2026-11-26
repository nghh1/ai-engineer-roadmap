class ToolExecutionError(RuntimeError):
    def __init__(self, message):
        super().__init__(message)

class CustomerSupportAssistantError(RuntimeError):
    def __init__(self, message):
        super().__init__(message)