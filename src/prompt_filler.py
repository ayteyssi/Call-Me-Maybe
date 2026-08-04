import json


class PromptFiller:
    """
    A class to build prompts for the llm (specalized for qwen3).
    """

    @staticmethod
    def format_functions(functions: list[dict]) -> str:
        """
        Format the functions definition in a string, omitting the
        returns statement because it is useless for the llm.

        Keyword arguments:
        functions -- the functions definition
        """
        formatted = ""
        for function in functions:
            function.pop("returns")
        formatted += json.dumps(functions)
        return formatted

    @classmethod
    def build_base_prompt(cls, functions: list[dict]) -> str:
        """
        Build the context part of the prompt for the llm to choose a function.

        Keyword arguments:
        functions -- the functions definition
        """
        prompt = (
            "<|im_start|>system\n"
            "You need to fill a json file containing a function's name and"
            " it's parameters to assist with the user query.\n"
            "You need to choose this function in the following json file:\n"
        )
        prompt += cls.format_functions(functions)
        prompt += "<|im_end|>\n"
        return prompt

    @staticmethod
    def rebuild_prompt(function: dict) -> str:
        """
        Re-build the context part of the prompt for the llm to choose
        parameters based on an already chosen function.

        Keyword arguments:
        function -- the already chosen function's definition
        """
        prompt = (
            "<|im_start|>system\n"
            "You are a function-call generator.\n"
            "You need to produce a json.\n"
            "Function:\n"
        )
        prompt += json.dumps(function)
        prompt += "<|im_end|>\n"
        return prompt

    @staticmethod
    def fill_user_s_prompt(user_query: str) -> str:
        """
        Fill the user's query - part of the prompt for the llm.

        Keyword arguments:
        user_query -- litteral
        """
        prompt = "<|im_start|>user\n"
        prompt += user_query
        prompt += "<|im_end|>\n"
        return prompt

    @staticmethod
    def fill_assistant_json_start() -> str:
        """
        Pre-fill a part of the llm's response so it only needs to choose
        a function name.
        """
        prompt = (
            '<|im_start|>assistant\n'
            '{"name":"'
        )
        return prompt

    @staticmethod
    def fill_until_params(func: str) -> str:
        """
        Pre-fill a part of the llm's response so it only needs to choose
        the function's parameters based on the previously chosen function.

        Keyword arguments:
        func -- the chosen function
        """
        prompt = (
            f"{func}\",\"parameters\":"
            "{"
        )
        return prompt

    @staticmethod
    def fill_param_name(name: str) -> str:
        """
        Pre-fill a part of the llm's response so it only needs to choose
        the content of the function's parameters based on the previously
        chosen function.

        Keyword arguments:
        name -- the parameter's name
        """
        prompt = f"\"{name}\":"
        return prompt

    @staticmethod
    def fill_param_content(content: str) -> str:
        """
        Fill the generated parameter's content in the prompt.

        Keyword arguments:
        content -- the parameter's content
        """
        prompt = f"{content},"
        return prompt
