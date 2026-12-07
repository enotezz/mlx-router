class Busy(Exception):
    pass


class InputTooLong(Exception):
    pass


class EmptyInput(Exception):
    pass


class RequestExpired(Exception):
    pass


class ShuttingDown(Exception):
    pass


def openai_error(message: str, type_: str, code: str, param: str | None = None) -> dict:
    return {"error": {"message": message, "type": type_, "code": code, "param": param}}
