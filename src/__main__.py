from .parsing import get_input
from llm_sdk.llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from .engine import Engine


def output_result(file: str, result: str) -> None:
    try:
        with open(file, "w") as f:
            f.write(result)
    except Exception as e:
        raise e


def main() -> None:
    try:
        params, output_file = get_input()
    except Exception as e:
        print(e)
        return

    llm = Small_LLM_Model()
    result = Engine(llm, params).process_prompts()

    try:
        output_result(output_file, result)
    except Exception as e:
        raise e


if __name__ == "__main__":
    main()
    """llm = Small_LLM_Model()
    tensors = llm.encode("<|im_start|>user\nChoose between 1 and 2.<|im_end|>"
                         "\n<|im_start|>assistant\nI choose the number ")
    print(tensors)
    print(tensors.tolist())
    print(tensors.tolist()[0])"""
