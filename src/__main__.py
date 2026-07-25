from .parsing import get_input
from pydantic import ValidationError
import json
from llm_sdk.llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from .engine import Engine


def output_result(result: str) -> None:
    ...


def main() -> None:
    try:
        params, output_file = get_input()
    except ValidationError as e:
        print("Format error in json file:")
        for error in e.errors():
            print(error["msg"])
        return
    except json.JSONDecodeError as e:
        print("Error while parsing json file:", e)
        return
    except Exception as e:
        print(e)
        return

    llm = Small_LLM_Model()
    result = Engine(llm, params).process_prompts()

    try:
        output_result(result)
    except Exception:
        ...


if __name__ == "__main__":
    main()
    """llm = Small_LLM_Model()
    tensors = llm.encode("<|im_start|>user\nChoose between 1 and 2.<|im_end|>"
                         "\n<|im_start|>assistant\nI choose the number ")
    tensors = tensors.tolist()[0]

    print(tensors)
    logits = llm.get_logits_from_input_ids(tensors)
    print(logits[15168])
    response = np.argmax(logits)
    print(response)
    print(llm.decode([14]))"""
