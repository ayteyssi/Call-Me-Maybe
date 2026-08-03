from sys import argv
try:
    from pydantic import (
        BaseModel,
        Field,
        field_validator,
        ValidationError
    )
except ModuleNotFoundError:
    print("Please run 'make install' command to install all dependencies "
          "in your environnement")
    exit()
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

    @field_validator('prompt')
    def exclude_unicode(cls, prompt: str) -> str:
        i = 0
        while i < len(prompt):
            if prompt[i] == '\\':
                if prompt[i + 1] == 'u':
                    raise ValueError(
                        "This program doesnt work well with Unicode characters"
                    )
                else:
                    i += 1
            i += 1
        return prompt


def parse_file(json_file: str, model: type) -> list[dict]:
    try:
        with open(json_file) as f:
            objects = json.loads(f.read())

    except json.JSONDecodeError as e:
        raise e
    except FileNotFoundError:
        raise FileNotFoundError(f"ERROR: File '{json_file}' not found.")
    except UnicodeDecodeError:
        raise ValueError("ERROR: Could not open file")
    except OSError as e:
        raise OSError(f"ERROR: {e} ({type(e).__name__})")

    if not isinstance(objects, list):
        raise ValueError(f"Format error in {json_file}")
    for i, object in enumerate(objects):
        if not isinstance(object, dict):
            raise ValueError(f"Format error in {json_file}")
        try:
            model(**object)
        except ValidationError:
            raise ValueError(
                f"Format error in file {json_file}, at object number {i + 1}")
        except Exception as e:
            raise e

    return objects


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
            parse_file(input["functions"], Function))
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"{input["functions"]} - "
                                   + e.msg, e.doc, e.pos)
    try:
        input["input"] = parse_file(input["input"], Prompt)
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"{input["input"]} - "
                                   + e.msg, e.doc, e.pos)

    output_file = input["output"]
    input.pop("output")
    return input, output_file
