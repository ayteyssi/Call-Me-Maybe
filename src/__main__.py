from .parsing import get_input
try:
    from llm_sdk.llm_sdk import Small_LLM_Model
except ModuleNotFoundError:
    print("[ERROR] Please run 'make install' command to install "
          "all dependencies in your environnement")
    exit()
from .engine import Engine
import json
from pathlib import Path


def output_result(file: str, result: str) -> None:
    """
    Create a json file (and it's path if the directory does not already exist)
    and outputs the result of the preceding program.

    Keyword arguments:
    file   -- path/file_name(.json) to access the output file
    result -- the program's result to output
    """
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
    # main()
    llm = Small_LLM_Model()
    print(llm.encode("fn_add_numbers"))
    print(llm.encode("fn_reverse_strings"))
