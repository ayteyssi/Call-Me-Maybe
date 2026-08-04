from llm_sdk.llm_sdk import Small_LLM_Model
from .prompt_filler import PromptFiller
from .constrain_decoding import ConstrainDecoding
from typing import Any


class Engine:
    """A manager for the llm to produce a formatted output"""

    def __init__(self,
                 llm: Small_LLM_Model,
                 params: dict) -> None:
        """Engine class constructor to initialize the object

        Keyword arguments:
        llm    -- an object representing a llm having encode, decode,
                  get_logits_from_input_ids and get_path_to_vocab_file methods
        params -- a dict containing functions definitions and prompts to answer
        """
        self.llm = llm
        self.params = params
        self.tree = self.create_tree()
        self.cd = ConstrainDecoding(llm)

    def create_tree(self) -> dict:
        """
        Create a tree structure with functions name's logits.
        This tree will be used to do some constrained decoding and batching.
        """
        functions = self.params["functions"]
        quote_token = self.llm.encode("\"").tolist()[0][0]
        encoded_funcs = [
            self.llm.encode(f"{func["name"]}").tolist()[0]
            for func in functions
        ]
        tree: dict = dict()

        for i, func in enumerate(encoded_funcs):
            temp_tree = tree
            for token in func:
                if token not in temp_tree.keys():
                    if token == func[-1]:
                        temp_tree[token] = dict()
                        temp_tree[token][quote_token] = functions[i]["name"]
                    else:
                        temp_tree[token] = dict()
                temp_tree = temp_tree[token]
        return tree

    def get_parameters(self, prompt: str, func_name: str) -> dict[str, Any]:
        """
        Fill the parameters field for the output of a user's prompt

        Keyword arguments:
        prompt    -- the prompt that will be submitted to the llm
        func_name -- the function already chosen by the llm
        """
        parameters = {}
        for func in self.params["functions"]:
            if func["name"] == func_name:
                parameters = func["parameters"]
                break

        result = dict()
        for key in parameters.keys():
            prompt += PromptFiller.fill_param_name(key)
            print(f"{key}: ", end="", flush=True)
            content, result[key] = (
                self.cd.get_parameter(prompt, parameters[key]["type"]))
            prompt += PromptFiller.fill_param_content(content)
        return result

    def get_function(self, func_name: str) -> dict:
        """
        Return the dict containing the function's definition.

        Keyword arguments:
        func_name -- the function's name which will be looked for
        """
        func: dict
        for func in self.params["functions"]:
            if func["name"] == func_name:
                return func
        return dict()  # for pylance

    def process_prompt(self,
                       prompt: str,
                       user_query: str) -> dict:
        """
        Call the llm to choose a function's name and parameters to satisfy the
        user's query.

        Keyword arguments:
        prompt     -- the base prompt containing context for the llm
        user_query -- the user's query the llm needs to respond
        """
        prompt += PromptFiller.fill_user_s_prompt(user_query)
        prompt += PromptFiller.fill_assistant_json_start()
        tokens = self.llm.encode(prompt).tolist()[0]
        result: dict[str, Any]

        result = dict()
        result["prompt"] = user_query
        print("Prompt:", user_query)
        print("Chosen function: \"", end="", flush=True)
        result["name"] = self.cd.get_constrained_value(tokens, self.tree)

        prompt = PromptFiller.rebuild_prompt(self.get_function(result["name"]))
        prompt += PromptFiller.fill_user_s_prompt(user_query)
        prompt += PromptFiller.fill_assistant_json_start()
        prompt += PromptFiller.fill_until_params(result["name"])
        print("Parameters:")
        result["parameters"] = self.get_parameters(prompt, result["name"])
        return result

    def process_prompts(self) -> list[dict]:
        """
        Put the result to every prompt in the result list
        """
        output = []
        prompt = PromptFiller.build_base_prompt(self.params["functions"])
        for query in self.params["input"]:
            output.append(self.process_prompt(prompt, query["prompt"]))
            print()
        return output
