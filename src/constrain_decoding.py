try:
    from llm_sdk.llm_sdk import Small_LLM_Model
    import numpy as np
except ModuleNotFoundError:
    print("[ERROR] Please run 'make install' command to install "
          "all dependencies in your environnement")
    exit()
from typing import Callable, Any
import json


def count_backslashes(string: str) -> int:
    count = 0
    for char in string:
        if char == '\\':
            count += 1
    return count


class GenerationError(Exception):
    """
    A custom Exception to indicate that the llm generated something
    that leads to an error.
    """

    def __init__(self, message: str) -> None:
        """GenerationError class constructor to initialize the object

        Keyword arguments:
        message -- the error message that will be displayed
        """
        self.message = message
        super().__init__(message)


class ConstrainDecoding:
    """
    A manager for the llm to generate correctly formatted json types, and
    coherent responses given the context.
    """

    def __init__(self, llm: Small_LLM_Model) -> None:
        """ConstrainDecoding class constructor to initialize the object

        Keyword arguments:
        llm -- an object representing a llm having encode, decode,
               get_logits_from_input_ids and get_path_to_vocab_file methods
        """
        self.llm = llm
        self.encoded_false: list[int] = llm.encode("false").tolist()[0]
        self.encoded_true: list[int] = llm.encode("true").tolist()[0]
        self.encoded_quote: int = llm.encode("\"").tolist()[0][0]
        self.tokens_limit: int = 100

    def get_constrained_next_token(self,
                                   tokens: list[int],
                                   valid_next_tokens: list[int]) -> int:
        """
        Call the llm to chose between the valid tokens.

        Keyword arguments:
        tokens            -- the prompt's token
        valid_next_tokens -- litteral
        """
        logits = self.llm.get_logits_from_input_ids(tokens)
        constrained_logits: list[float] = list()

        if self.encoded_quote in valid_next_tokens:
            if self.llm.decode([int(np.argmax(constrained_logits
                                              ))]).startswith("\""):
                return valid_next_tokens[self.encoded_quote]

        for i in valid_next_tokens:
            constrained_logits.append(logits[i])
        return valid_next_tokens[int(np.argmax(constrained_logits))]

    def get_constrained_value(self,
                              tokens: list[int],
                              tree: dict) -> str:
        """
        Use constrained decoding on the llm's generation to get a final
        value in the tree.

        Keyword arguments:
        tokens -- the prompt's token
        tree   -- the tree structure representing the available choices
                  of tokens
        """
        while not isinstance(tree, str):
            available_paths = list(tree.keys())
            if len(available_paths) > 1:
                next_token = self.get_constrained_next_token(tokens,
                                                             available_paths)
            else:
                next_token = available_paths[0]
            tokens.append(next_token)
            generated = self.llm.decode([next_token])
            print(generated, end="", flush=True)
            tree = tree[next_token]
        print()
        return tree

    def get_parameter(self, prompt: str, param_type: str) -> tuple[str, Any]:
        """
        Select the right way to use the llm depending on the
        param's content's type to generate.

        Keyword arguments:
        prompt     -- the prompt that will be submitted to the llm
        param_type -- the param's content's type to generate
        """
        value: Any
        match param_type:
            case "null":
                content, value = self.extract_null(prompt)
            case "number":
                content, value = self.extract_number(prompt)
            case "string":
                prompt += '"'
                print("\"", end="", flush=True)
                content, value = self.extract_string(prompt)
            case "boolean":
                content, value = self.extract_boolean(prompt)
            case "object":
                content, value = self.extract_object_or_list(prompt, dict)
            case "array":
                content, value = self.extract_object_or_list(prompt, list)
            case _:
                raise ValueError("Impossible to happen because of validation "
                                 "but now mypy is happy")

        return content, value

    def extract(self,
                prompt: str,
                get_final: Callable[[list[int]], None | str]) -> str:
        """
        Call the llm in order to generate a correct continuation
        for the prompt.

        Keyword arguments:
        prompt    -- the prompt that will be submitted to the llm
        get_final -- a function telling if the llm can stop generating, or
                     if what was generated leads to an error
        """
        generated_tokens: list[int] = []
        next_token: int | list[float]
        generated_len = 0
        generated = ""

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
            while True:
                next_token = int(np.argmax(logits))
                generated_tokens.append(next_token)
                try:
                    item = get_final(generated_tokens)
                    if not item:
                        tokens.append(next_token)
                        generated = self.llm.decode([next_token])
                        print(generated,
                              end="",
                              flush=True)
                        generated_len += len(generated)

                    break
                except GenerationError:
                    logits[next_token] = float("-inf")
                    generated_tokens.pop()

        print(item[generated_len - count_backslashes(item):])
        return item

    def extract_null(self, prompt: str) -> tuple[str, None]:
        """
        Generates a correct value for the json null type
        """
        print("null")
        return "null", None

    def extract_number(self, prompt: str) -> tuple[str, int | float]:
        """
        Generate a correct value for the json number type

        Keyword arguments:
        prompt -- the prompt that will be submitted to the llm
        """

        def get_final_number(generated_tokens: list[int]) -> None | str:
            """
            Tell if the llm can stop generating, or if what was generated
            leads to an error.

            Keyword arguments:
            generated_tokens -- the tokens of the prompt the llm needs
                                to generate the continuation
            """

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
                elif len(final) == 0:
                    raise GenerationError(
                        "At least a number must be generated"
                    )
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
        """
        Generates a correct value for the json string type

        Keyword arguments:
        prompt -- the prompt that will be submitted to the llm
        """

        def get_final_string(generated_tokens: list[int]) -> None | str:
            """
            Tell if the llm can stop generating, or if what was generated
            leads to an error.

            Keyword arguments:
            generated_tokens -- the tokens of the prompt the llm needs
                                to generate the continuation
            """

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
        """
        Generates a correct value for the json boolean type

        Keyword arguments:
        prompt -- the prompt that will be submitted to the llm
        """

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
            print("false")
            return "false", False
        print("true")
        return "true", True

    def extract_object_or_list(self, prompt: str, type: type
                               ) -> tuple[str, Any]:
        """
        Generates a correct value for the json object or array type

        Keyword arguments:
        prompt -- the prompt that will be submitted to the llm
        type   -- precisions on the type (object(dict) or array(list))
        """

        def get_final_object_or_list(generated_tokens: list[int],
                                     ) -> None | str:
            """
            Tell if the llm can stop generating, or if what was generated
            leads to an error.

            Keyword arguments:
            generated_tokens -- the tokens of the prompt the llm needs
                                to generate the continuation
            """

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
