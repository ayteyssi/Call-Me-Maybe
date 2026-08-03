try:
    from llm_sdk.llm_sdk import Small_LLM_Model
    import numpy as np
except ModuleNotFoundError:
    print("Please run 'make install' command to install all dependencies "
          "in your environnement")
    exit()
from typing import Callable, Any
import json


class GenerationError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class ConstrainDecoding:
    def __init__(self, llm: Small_LLM_Model) -> None:
        self.llm = llm
        self.encoded_false = llm.encode("false").tolist()[0]
        self.encoded_true = llm.encode("true").tolist()[0]
        self.tokens_limit = 100

    def get_constrained_next_token(self,
                                   tokens: list[int],
                                   valid_next_tokens: list[int]) -> int:
        logits = self.llm.get_logits_from_input_ids(tokens)
        constrained_logits = list()

        for i in valid_next_tokens:
            constrained_logits.append(logits[i])
        return valid_next_tokens[np.argmax(constrained_logits)]

    def get_constrained_value(self,
                              tokens: list[int],
                              tree: dict) -> str:
        while not isinstance(tree, str):
            available_paths = list(tree.keys())
            if len(available_paths) > 1:
                next_token = self.get_constrained_next_token(tokens,
                                                             available_paths)
            else:
                next_token = available_paths[0]
            tokens.append(next_token)
            tree = tree[next_token]
        return tree

    def get_parameter(self, prompt: str, param_type: str) -> tuple[str, Any]:
        value: Any
        match param_type:
            case "null":
                content, value = self.extract_null(prompt)
            case "number":
                content, value = self.extract_number(prompt)
            case "string":
                prompt += '"'
                content, value = self.extract_string(prompt)
            case "boolean":
                content, value = self.extract_boolean(prompt)
            case "object":
                content, value = self.extract_object_or_list(prompt, dict)
            case "array":
                content, value = self.extract_object_or_list(prompt, list)
            case _:
                raise ValueError("Impossible to happen but now mypy is happy")

        return content, value

    def extract(self, prompt: str,
                get_final: Callable[[list[int]], None | str]) -> str:
        generated_tokens = []
        next_to_avoid: list = []
        next_token: int | list[float]

        tokens = self.llm.encode(prompt).tolist()[0]
        item = None

        while not item:
            if len(generated_tokens) > self.tokens_limit:
                raise GenerationError(
                    f"Too many tokens generated {self.tokens_limit} "
                    "- Possible endless loop"
                    " which may be due to an llm's mistake."
                )
            logits = self.llm.get_logits_from_input_ids(tokens)
            for token in next_to_avoid:
                logits[token] = float("-inf")
            next_token = int(np.argmax(logits))
            # print(self.llm.decode([next_token]), end="", flush=True)
            generated_tokens.append(next_token)
            try:
                item = get_final(generated_tokens)
            except GenerationError:
                next_to_avoid.append(next_token)
                generated_tokens.pop()
            else:
                tokens.append(next_token)
                next_to_avoid = []

        return item

    def extract_null(self, prompt: str) -> tuple[str, None]:
        return "null", None

    def extract_number(self, prompt: str) -> tuple[str, int | float]:

        def get_final_number(generated_tokens: list[int]) -> None | str:
            final = ""
            dot = False
            generated = self.llm.decode(generated_tokens)

            for i, char in enumerate(generated):
                if generated[0] == '-' and i == 0:
                    final += char
                    continue
                if char in "0123456789.":
                    if char == '.':
                        if not dot:
                            dot = True
                        else:
                            raise GenerationError("Multiple points generated")
                    final += char
                else:
                    return final
            return None

        try:
            number = self.extract(prompt, get_final_number)
        except GenerationError as e:
            number = "0"
            print("\n[ERROR]", e)

        if '.' in number:
            return number, float(number)
        return number, int(number)

    def extract_string(self, prompt: str) -> tuple[str, str]:

        def get_final_string(generated_tokens: list[int]) -> None | str:
            final = ""
            generated = self.llm.decode(generated_tokens)

            i = 0
            while i < len(generated):
                if generated[i] == '\\':
                    if i < len(generated) - 1:
                        if (generated[i + 1] in
                                ['"', '/', '\\', 'b', 'f', 'n', 'r', 't']):
                            final += '\\' + generated[i + 1]
                            i += 2
                        else:
                            raise GenerationError(
                                "Bad character following a '\\'"
                            )
                    else:
                        break
                elif generated[i] != '"':
                    final += generated[i]
                    i += 1
                else:
                    final += '"'
                    final = final.replace(r"\\", "\\")
                    return final
            return None

        try:
            string = self.extract(prompt, get_final_string)
        except GenerationError as e:
            string = '"'
            print("\n[ERROR]", e)

        return '"' + string, string[:-1]

    def extract_boolean(self, prompt: str) -> tuple[str, bool]:
        diff_index = 0
        for i in range(min(len(self.encoded_false), len(self.encoded_true))):
            if self.encoded_false[i] != self.encoded_true[i]:
                diff_index = i

        tokens = self.llm.encode(prompt).tolist()[0]
        for i in range(diff_index):
            tokens += self.encoded_true[i]

        logits = self.llm.get_logits_from_input_ids(tokens)
        if (logits[self.encoded_false[diff_index]] >
                logits[self.encoded_true[diff_index]]):
            return "false", False
        return "true", True

    def extract_object_or_list(self, prompt: str, type: type
                               ) -> tuple[str, Any]:

        def get_final_object_or_list(generated_tokens: list[int],
                                     ) -> None | str:
            delimiters = ["start"]
            generated = self.llm.decode(generated_tokens)
            count = 0

            if len(generated_tokens) == 1:
                if ((type == dict and generated[0] != '{')
                        or (type == list and generated[0] != '[')):
                    raise GenerationError(
                        "First char needs to be an opening delimiter.")

            for i, char in enumerate(generated):
                match delimiters[-1]:
                    case '"':
                        match char:
                            case '"':
                                if count % 2 == 0:
                                    delimiters.pop()
                                count = 0
                            case '\\':
                                count += 1
                            case _:
                                count = 0
                    case _:
                        match char:
                            case '{':
                                delimiters.append('{')
                            case '[':
                                delimiters.append('[')
                            case '"':
                                delimiters.append('"')
                            case '}':
                                if delimiters[-1] != '{':
                                    raise GenerationError(
                                        "Bad ending delimiter")
                                delimiters.pop()
                            case ']':
                                if delimiters[-1] != '[':
                                    raise GenerationError(
                                        "Bad ending delimiter")
                                delimiters.pop()
                            case _:
                                pass

                if len(delimiters) == 1:
                    return generated[:i + 1]
            return None

        try:
            value = self.extract(prompt, get_final_object_or_list)
            json.loads(value)
        except GenerationError as e:
            if type == dict:
                value = "{}"
            else:
                value = "[]"
            print("\n[ERROR]", e)
        except json.JSONDecodeError:
            if type == dict:
                value = "{}"
            else:
                value = "[]"

        return value, json.loads(value)
