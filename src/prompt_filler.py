import json


class PromptFiller:
    @staticmethod
    def format_functions(functions: list[dict]) -> str:
        formatted = ""
        for function in functions:
            function.pop("returns")
        formatted += json.dumps(functions)
        return formatted

    @classmethod
    def build_base_prompt(cls, functions: list[dict]) -> str:
        prompt = (
            "<|im_start|>system\n"
            "You need to fill a json file containing a function's name and"
            " it's parameters to assist with the user query.\n"
            "You need to choose this function as well as the parameters, in"
            " the following json file:\n"
        )
        prompt += cls.format_functions(functions)
        prompt += "<|im_end|>\n"
        return prompt

    @staticmethod
    def fill_user_s_prompt(user_query: str) -> str:
        prompt = "<|im_start|>user\n"
        prompt += user_query
        prompt += "<|im_end|>\n"
        return prompt

    @staticmethod
    def fill_assistant_json_start() -> str:
        prompt = (
            '<|im_start|>assistant\n'
            '{"name":"'
        )
        return prompt
