def openai_error(message: str, type_: str, code: str) -> dict:
    return {"error": {"message": message, "type": type_, "code": code}}
