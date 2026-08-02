from llm_sdk.llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from .prompt_filler import PromptFiller
from .constrain_decoding import ConstrainDecoding
import json
from typing import Any


class Engine:
    def __init__(self,
                 llm: Small_LLM_Model,
                 params: dict) -> None:
        self.llm = llm
        self.params = params
        self.tree = self.create_tree()
        self.cd = ConstrainDecoding(llm)

    def create_tree(self) -> dict:
        functions = self.params["functions"]
        quote_token = self.llm.encode("\"").tolist()[0][0]
        encoded_funcs = [
            self.llm.encode(f"{func["name"]}").tolist()[0]
            for func in functions
        ]
        tree = dict()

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
        parameters = {}
        for func in self.params["functions"]:
            if func["name"] == func_name:
                parameters = func["parameters"]
                break

        result = dict()
        for key in parameters.keys():
            prompt += PromptFiller.fill_param_name(key)
            content, result[key] = (
                self.cd.get_parameter(prompt, parameters[key]["type"]))
            prompt += PromptFiller.fill_param_content(content)
        return result

    def get_function(self, func_name: str) -> dict:
        for func in self.params["functions"]:
            if func["name"] == func_name:
                return func
        return dict()  # for pylance

    def process_prompt(self,
                       prompt: str,
                       user_query: str) -> str:
        prompt += PromptFiller.fill_user_s_prompt(user_query)
        prompt += PromptFiller.fill_assistant_json_start()
        tokens = self.llm.encode(prompt).tolist()[0]

        result = dict()
        result["prompt"] = user_query
        result["name"] = self.cd.get_constrained_value(tokens, self.tree)

        prompt = PromptFiller.rebuild_prompt(self.get_function(result["name"]))
        prompt += PromptFiller.fill_user_s_prompt(user_query)
        prompt += PromptFiller.fill_assistant_json_start()
        prompt += PromptFiller.fill_until_params(result["name"])
        result["parameters"] = self.get_parameters(prompt, result["name"])
        print(result)
        return json.dumps(result)

    def process_prompts(self) -> str:
        output = "[\n"
        prompt = PromptFiller.build_base_prompt(self.params["functions"])
        for query in self.params["input"]:
            output += self.process_prompt(prompt, query["prompt"])
            if query != self.params["input"][-1]:
                output += ","
            output += "\n"
        output += "]"
        return output
