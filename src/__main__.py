from .parsing import get_input
from llm_sdk.llm_sdk import Small_LLM_Model
from .engine import Engine
import json
from pathlib import Path


def output_result(file: str, result: str) -> None:
    try:
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        with open(file, "w") as f:
            f.write(result)

    except PermissionError:
        print("Can't create file - Permission denied.")
    except OSError as e:
        print(f"ERROR: {e} ({type(e).__name__})")


def main() -> None:
    try:
        params, output_file = get_input()
    except Exception as e:
        print(e)
        return

    llm = Small_LLM_Model()
    result = Engine(llm, params).process_prompts()

    output_result(output_file, json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
