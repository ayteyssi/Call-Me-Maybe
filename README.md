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

**Constrained decoding** was the main goal of this project. It permits a light AI (such as `Qwen/Qwen3-0.6B`) to create syntactically-perfect output (JSON in our case). 

However, I had two choices:
- Generate each character of the JSON output using AI and constrained decoding
- Create sort of a *fill-in-the-blank JSON* that the AI only need to fill through constrained decoding.

For optimization purpose, I chose the second option. Still getting through constrained decoding, but in a way that my program is still fast enough, even on an hardware with limited processing power.

To that end, a **batching system** has been implemented in the function choice  part. Which prevents the AI from generating the whole function name, and **auto-fills** parts that can be.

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
In this example case, we can see that the start always leads to the *token* `8822`, which, we can assume, probably represents the `fn_` at the start of the function's name.

Also, the **termination condition** does not look useful in this particular case. But in a scenario where we have the choice, either to stop and return the function's name, or to continue generating *tokens*. It is essential. This can supposedly happen due to similar function's name, but with an extended name. Such as `fn_add_numbers` and `fn_add_numbers_and_bool`.

In this program, the termination condition consists in briefly stopping constrained decoding and using `decode` on the next generated *token*. If the first character of the *token* is a `"`, it is a termination condition. In any other case, the generation continues through contrained decoding.

### Generating parameters of correct JSON types


## Performance analysis

>

## Challenges faced

>

## Implemented bonuses

Two bonuses were already explained:
- Demonstration of how encoding and decoding integrate with constrained decoding
- 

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