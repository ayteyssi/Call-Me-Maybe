from sys import argv
from pydantic import BaseModel, Field, field_validator
from enum import Enum
import json
from typing import Any


class PossibleType(Enum):
    null = "null"
    number = "number"
    string = "string"
    boolean = "boolean"
    object = "object"
    array = "array"


class TypeFormat(BaseModel):
    type: PossibleType


class Function(BaseModel):
    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, TypeFormat]
    returns: TypeFormat

    @field_validator("parameters")
    def validate_parameters(cls, parameters: dict[str, TypeFormat]
                            ) -> dict[str, TypeFormat]:
        for key in parameters.keys():
            if len(key) < 1:
                raise ValueError("A parameter's name cannot be empty")
        return parameters


class Prompt(BaseModel):
    prompt: str


def parse_functions_definition(json_file: str) -> list[dict]:
    with open(json_file) as f:
        functions = json.loads(f.read())
    [Function(**function) for function in functions]
    return (functions)


def parse_prompts(json_file: str) -> list[Prompt]:
    with open(json_file) as f:
        prompts = json.loads(f.read())
    [Prompt(**prompt) for prompt in prompts]
    return prompts


def raise_argv_error() -> None:
    raise ValueError("Error while parsing arguments\n"
                     "Expected format: uv run python -m src "
                     "[--functions_definition <function_definition_file>] "
                     "[--input <input_file>] "
                     "[--output <output_file>]")


def parse_argv() -> dict[str, Any]:
    argv.pop(0)
    files = {}
    if len(argv) > 6 or len(argv) % 2 == 1:
        raise_argv_error()

    try:
        findex = argv.index("--functions_definition")
    except ValueError:
        findex = -2
    if findex == -2:
        files["functions"] = "data/input/functions_definition.json"
    else:
        files["functions"] = argv[findex + 1]

    try:
        iindex = argv.index("--input")
    except ValueError:
        iindex = -2
    if iindex == -2:
        files["input"] = "data/input/function_calling_tests.json"
    else:
        files["input"] = argv[iindex + 1]

    try:
        oindex = argv.index("--output")
    except ValueError:
        oindex = -2
    if oindex == -2:
        files["output"] = "data/output/function_calls.json"
    else:
        files["output"] = argv[oindex + 1]

    possible_flags = [
        "--functions_definition",
        "--input",
        "--output"
    ]
    if (findex % 2 == 1 or iindex % 2 == 1 or oindex % 2 == 1
            or (len(argv) > 0 and argv[0] not in possible_flags)
            or (len(argv) > 2 and argv[2] not in possible_flags)
            or (len(argv) > 4 and argv[4] not in possible_flags)):
        raise_argv_error()
    return files


def get_input() -> tuple[dict[str, list[dict]], str]:
    input = parse_argv()
    try:
        input["functions"] = (
            parse_functions_definition(input["functions"]))
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"{input["functions"]} - "
                                   + e.msg, e.doc, e.pos)
    try:
        input["input"] = parse_prompts(input["input"])
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"{input["input"]} - "
                                   + e.msg, e.doc, e.pos)

    output_file = input["output"]
    input.pop("output")
    return input, output_file
