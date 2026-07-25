from llm_sdk.llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from .prompt_filler import PromptFiller


class Engine:
    def __init__(self,
                 llm: Small_LLM_Model,
                 params: dict) -> None:
        self.llm = llm
        self.params = params
        self.tree = self.create_tree()

    def create_tree(self) -> dict:
        functions = self.params["functions"]

        encoded_funcs = [
            self.llm.encode(f"{func["name"]}\"").tolist()[0]
            for func in functions
        ]
        tree = dict()

        for i, func in enumerate(encoded_funcs):
            temp_tree = tree
            for tensor in func:
                if tensor not in temp_tree.keys():
                    if tensor == func[-1]:
                        temp_tree[tensor] = functions[i]["name"]
                    else:
                        temp_tree[tensor] = dict()
                temp_tree = temp_tree[tensor]
        return tree

    def process_prompt(self,
                       prompt: str,
                       user_query: str) -> str:
        prompt += PromptFiller.fill_user_s_prompt(user_query)
        prompt += PromptFiller.fill_assistant_json_start()
        return prompt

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
