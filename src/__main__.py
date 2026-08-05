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
    """
    Run the parsing, create an instance of the llm, run the main program
    and output it.
    When instantiating the llm, the default llm model is Qwen/Qwen3-0.6B
    But other llm models (such as Qwen3/Qwen3-1.7B or
    HuggingFaceTB/SmolLM2-1.7B-Instruct) can be used by putting it in the
    first parameter of the instantiation.
    """
    try:
        params, output_file = get_input()
    except Exception as e:
        print(e)
        return

    try:
        llm = Small_LLM_Model()
    except Exception:
        print("[ERROR] Could not load the requested llm Model")
        return
    result = Engine(llm, params).process_prompts()

    output_result(output_file, json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
