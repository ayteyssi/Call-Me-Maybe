*This project has been created as part of the 42 curriculum by ayteyssi.*

# call me maybe

> Does LLMs speak the language of computers? We'll find out.

## Description

**call me maybe** is a function calling tool that translates natural language prompts
into structured, machine-executable function calls. Given a prompt such as *"What is
the sum of 40 and 2?"*, the program does not answer the question in prose — instead it
outputs the function to call and its typed arguments, e.g.:

```json
{
  "name": "fn_add_numbers",
  "parameters": {"a": 40, "b": 2}
}
```

The project uses a small local model (`Qwen/Qwen3-0.6B` by default) together with
**constrained decoding**: at each generation step, the logits produced by the model are
filtered so that only tokens compatible with valid JSON *and* the expected function
schema (defined in `functions_definition.json`) can be selected. This removes any
reliance on the model "getting lucky" with its formatting and guarantees that every
output is syntactically valid, schema-compliant JSON.

The program reads a list of natural-language prompts and a list of available function
definitions, and produces a single JSON file mapping each prompt to the function name
and arguments that should be called to answer it.

## Instructions

### Requirements

- Python 3.10 or later
- [`uv`](https://docs.astral.sh/uv/) for dependency management

### Installation

```bash
make install
```

This installs the project dependencies (`numpy`, `pydantic`, ...) using `uv`.

### Running the program

```bash
uv run python -m src [--functions_definition <function_definition_file>] [--input <input_file>] [--output <output_file>]
```

By default, the program reads input files from `data/input/` and writes its output to
`data/output/`. Custom paths can be provided with `--functions_definition`, `--input`,
and `--output`.

### Makefile targets

```bash
make install      # install dependencies with uv
make run          # run the main script
make run ARGS=""  # run the script specifying arguments
make debug        # run the main script under pdb
make clean        # remove __pycache__, .mypy_cache, etc.
make lint         # run flake8 and mypy
```

## Design decisions

**Constrained decoding** was the main goal of this project. It permits a light AI/LLM (such as `Qwen3-0.6B`) to create syntactically-perfect output (JSON in our case). 

However, I had two choices:
- Generate each character of the JSON output using LLM and constrained decoding
- Create sort of a *fill-in-the-blank* JSON that the LLM only need to fill through constrained decoding.

For *optimization* purpose, I chose the second option. Still getting through constrained decoding, but in a way that my program is still fast enough, even on an hardware with limited processing power. This functioning is called **batching**, which means that everything that can be generated, without the LLM's inference, is created by the base program.

To that end, a **batching system** also has been implemented in the function choice  part. Which prevents the LLM from generating the whole function name, and **auto-fills** parts that can be.

---

Another design has been made for building prompts for the LLM. Since this project is oriented towards `Qwen3-0.6B`, prompts are built corresponding Qwen's documentation (cf. [Resources](#resources) section). This may create confusion for light LLM models other than Qwen.

## Algorithm explanation

There are two main algorithms, one filling the function's name, and the other filling the parameters.

### Generating the function's name with constrained decoding and batching:

The function's name are extracted, `encoded`, and a **tree structure** is created.

Given the 2 functions `fn_add_numbers` and `fn_reverse_string`, are respectively created these *tensors* (which are sorts of list of *tokens*, representing the function's name) `[8822, 2891, 32964]`, `[8822, 43277, 33500]`.

Given these *tensors*, the following tree structure is created:
```text
Start
└── 8822
    ├── 2891
    │   └── 32964
    │       └── termination condition
    │           └── "fn_add_numbers"
    └── 43277
        └── 33500
            └── termination condition
                └── "fn_reverse_string"

```
In this example case, we can see that the start always leads to the *token* `8822`, which, we can assume, probably represents the `fn_` at the start of the function's name. In such situations (where there is only **one possible choice**), constrained decoding isn't even involved, since we don't need the llm to make a choice between multiple possible tokens (again because there is only one choice).

Also, the **termination condition** does not look useful in this particular case. But in a scenario where we have the choice, either to stop and return the function's name, or to continue generating *tokens*. It is essential. This can supposedly happen due to similar function's name, but with an extended name. Such as `fn_add_numbers` and `fn_add_numbers_and_bool`.

In this program, the termination condition consists in briefly stopping constrained decoding and using `decode` on the next generated *token*. If the first character of the *token* is a `"`, it is interpreted as a termination condition. In any other case, the generation continues through contrained decoding.

### Generating parameters of correct JSON types

The challenge here, is generating values with correct JSON format and of correct types, even if the value itself is wrong.

The `null` type as a fixed value and is filled using batching. The simple type `boolean` is filled through constrained decoding on the first generated *token*, and batching. A similar system to the one generating function's name.

For more complex types (`number`, `string`, `object` and `array`), the generated *token* is `decoded` (to get it's readable value), and analyzed. For now, constrained decoding is not involved. But if the *token* breaks the JSON structure, the generated value is denied. Then when re-choosing the *token*, constrained decoding is implied to exclude these *tokens* that break the structure.

## Performance analysis

Since `Qwen3-0.6B` is a very **light LLM**, and that my implementation limits it's calls to the LLM as much as possible. The perfomances should be great on correct hardware.

With default arguments, the program takes **30-40 seconds** on an **Intel Ultra 7 265** CPU (with 16GB of RAM), and **4-7 seconds** on a **RTX 4050** (with 6GB of VRAM). These timing do **not** include the model's downloading and installation that occurs the first time that the program is launched.  

## Challenges faced

Since the LLM does not generate *tokens* representing a single character, and that every LLM tokenize strings differently. It brought a lot of complexity to the logic I needed to imply.

## Implemented bonuses

Two bonuses were already explained:
- Demonstration of how encoding and decoding integrate with constrained decoding
- Performance optimizations (batching)

But two other bonuses have been implemented:
- Support for multiple LLM models beyond `Qwen/Qwen3-0.6B`
- Visualization of the generation process

### Multiple LLM models

To change the used LLM model, you can precise the value in the main on the line instantiating the LLM (`src/__main__.p`y -- `line 49`).

When instantiating the llm, the default llm model is `Qwen/Qwen3-0.6B` But other llm models (such as `Qwen3/Qwen3-1.7B` or `HuggingFaceTB/SmolLM2-1.7B-Instruct`) can be used by putting it in the first parameter of the instantiation.

e.g. :
```python
llm = Small_LLM_Model("Qwen3/Qwen3-1.7B")
```

### Visualizer

The generated LLM's responses are printed on the standard input.

e.g. :

```
Prompt: What is the sum of 2 and 3?
Chosen function: "fn_add_numbers"
Parameters:
a: 2
b: 3
```

## Testing strategy

The given *testing scenario* is pretty complete when testing **function choice** and the **generation of number and string types** of parameters. But it lacks so tests for **boolean, null, array and object generation**.

The solution was simple: I just imagined and released more function definitions and new prompts.

## Example usage

```bash
make run
```

Given the following input in `function_calling_tests.json`:

```json
[
  {"prompt": "What is the sum of 2 and 3?"},
  {"prompt": "Reverse the string 'hello'"}
]
```

the program produces `data/output/function_calling_results.json`:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2, "b": 3}
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {"s": "hello"}
  }
]
```

## Resources

- [Qwen's documentation](https://qwen.readthedocs.io/en/latest/getting_started/concepts.html)
- [JSON types documentation](https://www.w3schools.com/js/js_json_datatypes.asp)
- [PEP 257 Docstring conventions](https://peps.python.org/pep-0257/)