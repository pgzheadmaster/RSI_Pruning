"""A bounded multi-turn editor using Ornith's native tool-call messages."""

from __future__ import annotations

import json
import math
import re
from time import monotonic
from pathlib import Path


_CALL = re.compile(
    r"<tool_call>\s*<function=([A-Za-z_][A-Za-z0-9_]*)>\s*"
    r"(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
_PARAMETER = re.compile(
    r"\s*<parameter=([A-Za-z_][A-Za-z0-9_]*)>\s*"
    r"(.*?)\s*</parameter>",
    re.DOTALL,
)
_TOOL_MARKERS = ("<tool_call>", "</tool_call>", "<function=", "<parameter=")
_ERRORS = (ValueError, SyntaxError, TimeoutError)


def _split_thinking(text: str) -> tuple[str, str]:
    reasoning, close, action = text.partition("</think>")
    if not close:
        raise ValueError("Complete the thinking section with </think>, then return one tool call or the submission.")
    reasoning = reasoning.strip().removeprefix("<think>").strip()
    action = action.strip()
    if not action or "<think>" in action or "</think>" in action:
        raise ValueError("Return exactly one action after the completed thinking section.")
    return reasoning, action


def _invalid_constant(value: str):
    raise ValueError(f"Non-finite JSON value {value!r} is not allowed.")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        _invalid_constant(value)
    return result


def _check_argument(value, schema: dict, name: str) -> None:
    kind = schema.get("type")
    checks = {
        "string": lambda: isinstance(value, str),
        "integer": lambda: type(value) is int,
        "number": lambda: type(value) is int or (type(value) is float and math.isfinite(value)),
        "boolean": lambda: type(value) is bool,
        "array": lambda: isinstance(value, list),
        "object": lambda: isinstance(value, dict),
        "null": lambda: value is None,
    }
    types = [kind] if isinstance(kind, str) else kind
    if types and not any(checks[k]() for k in types if k in checks):
        raise ValueError(f"Tool parameter {name!r} must have type {kind}.")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"Tool parameter {name!r} is outside its allowed values.")
    if isinstance(value, list) and "items" in schema:
        for item in value:
            _check_argument(item, schema["items"], name)


def _parse_call(text: str, schemas: dict) -> tuple[str, dict] | None:
    if not any(marker in text for marker in _TOOL_MARKERS):
        return None
    match = _CALL.fullmatch(text)
    if not match:
        raise ValueError("Return exactly one complete native tool call, with no text around it.")
    name, parameters = match.groups()
    if name not in schemas:
        raise ValueError(f"Unknown tool {name!r}. Select a listed stage tool.")
    schema = schemas[name]["function"].get("parameters", {})
    properties = schema.get("properties", {})
    arguments = {}
    while parameters.strip():
        field = _PARAMETER.match(parameters)
        if not field:
            raise ValueError("Use one complete <parameter=name>value</parameter> for each argument.")
        parameter, value = field.groups()
        if parameter not in properties or parameter in arguments:
            raise ValueError(f"Unexpected or repeated parameter {parameter!r} for {name!r}.")
        spec = properties[parameter]
        if spec.get("type") != "string":
            try:
                value = json.loads(value, parse_constant=_invalid_constant, parse_float=_finite_float)
            except json.JSONDecodeError as error:
                raise ValueError(f"Use a valid JSON value for parameter {parameter!r}.") from error
        _check_argument(value, spec, parameter)
        arguments[parameter] = value
        parameters = parameters[field.end():]
    missing = set(schema.get("required", ())) - arguments.keys()
    if missing:
        raise ValueError("Missing tool parameter(s): " + ", ".join(sorted(missing)))
    return name, arguments


def _parse_calls(text: str, schemas: dict) -> list[tuple[str, dict]]:
    if not any(marker in text for marker in _TOOL_MARKERS):
        return []
    opening = "<tool_call>"
    preface, start, body = text.partition(opening)
    if not start or any(marker in preface for marker in _TOOL_MARKERS):
        raise ValueError("Begin each native tool call with <tool_call>.")
    calls = []
    close = "</tool_call>"
    remaining = start + body
    while remaining:
        if not remaining.startswith(opening):
            raise ValueError("Return native tool calls consecutively after the optional preface.")
        end = remaining.find(close)
        if end < 0:
            if calls:
                break
            raise ValueError("Close the native tool call with </tool_call>.")
        offset = end + len(close)
        calls.append(_parse_call(remaining[:offset], schemas))
        remaining = remaining[offset:].lstrip()
    return calls


def _generate_turn(model, tokenizer, messages, schemas, max_new_tokens, max_time, *, enable_thinking, max_thinking_tokens=None):
    import torch

    rendered = tokenizer.apply_chat_template(
        messages,
        tools=schemas,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
    device = model.get_input_embeddings().weight.device
    inputs = inputs.to(device)
    prompt_len = inputs["input_ids"].shape[-1]

    eos = getattr(model.generation_config, "eos_token_id", None)
    end_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    end_ids.update((tokenizer.eos_token_id, tokenizer.pad_token_id))
    end_ids.discard(None)

    first_budget = max_new_tokens
    if enable_thinking and max_thinking_tokens and max_thinking_tokens < max_new_tokens:
        first_budget = max_thinking_tokens

    generated = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        max_new_tokens=first_budget,
        max_time=max_time,
        do_sample=False,
        use_cache=True,
    )
    new_tokens = generated[0, prompt_len:].tolist()
    raw = tokenizer.decode(new_tokens, skip_special_tokens=False)

    # Budget-forcing: if thinking hit the cap without finishing, force </think> and generate the tool call cleanly
    if enable_thinking and max_thinking_tokens and len(new_tokens) >= first_budget and (not new_tokens or new_tokens[-1] not in end_ids):
        rem_budget = max(256, max_new_tokens - len(new_tokens))
        if "</think>" not in raw:
            close_ids = tokenizer.encode("\n</think>\n", add_special_tokens=False)
            close_t = torch.tensor([close_ids], dtype=generated.dtype, device=device)
            continued = torch.cat([generated, close_t], dim=1)
        else:
            continued = generated
        attn2 = torch.ones_like(continued)
        generated2 = model.generate(
            input_ids=continued,
            attention_mask=attn2,
            max_new_tokens=rem_budget,
            max_time=max_time,
            do_sample=False,
            use_cache=True,
        )
        new_tokens = generated2[0, prompt_len:].tolist()
        raw = tokenizer.decode(new_tokens, skip_special_tokens=False)

    last = len(new_tokens)
    while last and new_tokens[last - 1] in end_ids:
        last -= 1
    return raw, tokenizer.decode(new_tokens[:last], skip_special_tokens=False), len(new_tokens)


def _log(file, **entry) -> None:
    file.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    file.flush()


def _tool_response(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return raw.replace("<", "\\u003c").replace(">", "\\u003e")


def _repair(messages, error: str) -> None:
    messages.extend([
        {"role": "assistant", "content": ""},
        {"role": "user", "content": error},
    ])


def run_editor_session(
    model,
    tokenizer,
    messages,
    tools,
    accept,
    output,
    *,
    max_turns=10,
    max_new_tokens=8192,
    max_generated_tokens=12288,
    evidence=None,
    evidence_prefix="obs",
    timeout_seconds=600,
    max_tool_calls=None,
    max_result_bytes=4096,
    submission_tool=None,
    enable_thinking=False,
    max_thinking_tokens=None,
    handoff_on_thinking_limit=False,
    submission_reserve=0,
    submission_evidence_tool=None,
    submission_evidence_minimum=1,
    submission_reminder="Submit the final program using the observations available.",
):
    """Run one independent stage and return the result validated by accept(final_text).

    Tools map their name to an OpenAI function schema and a keyword callable.
    An optional evidence list receives only successful, JSON-compatible observations.
    A handler should enforce its own execution limit; this loop caps turns, generated
    tokens and tool calls and checks the session deadline at each step.
    """
    if max_tool_calls is None:
        max_tool_calls = max_turns
    if min(max_turns, max_new_tokens, max_generated_tokens, max_result_bytes, timeout_seconds) <= 0 or max_tool_calls < 0:
        raise ValueError("Invalid editor session budgets.")
    messages = list(messages)
    schemas = {name: definition for name, (definition, _) in tools.items()}
    if submission_tool is not None and submission_tool not in schemas:
        raise ValueError("Register the native submission tool before using it.")
    if submission_reserve and (not enable_thinking or not submission_tool or max_turns < 3
                               or not 0 < submission_reserve < max_generated_tokens):
        raise ValueError("Reserve submission tokens only for a Thinking session with a submission tool.")
    if any(schema.get("type") != "function" or schema.get("function", {}).get("name") != name
           for name, schema in schemas.items()):
        raise ValueError("Each tool registration must match an OpenAI function schema.")
    evidence = [] if evidence is None else evidence
    logs = Path(output) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    deadline = monotonic() + timeout_seconds
    tokens = 0
    calls = 0
    finalizing = False

    with (
        (logs / "editor_generations.jsonl").open("w", encoding="utf-8") as generations,
        (logs / "editor_thinking.jsonl").open("w", encoding="utf-8") as thinking,
        (logs / "editor_events.jsonl").open("w", encoding="utf-8") as events,
    ):
        for turn in range(1, max_turns + 1):
            if submission_reserve and not finalizing and (
                tokens >= max_generated_tokens - submission_reserve or turn > max_turns - 2 or calls >= max_tool_calls
            ):
                finalizing = True
                _log(events, turn=turn, action="handoff", reason="reserve_for_submission", generated_tokens=tokens)
            available = max_generated_tokens - tokens
            if submission_reserve and not finalizing:
                available -= submission_reserve
            elif finalizing and turn < max_turns and available > 2048:
                available = max(2048, available - 2048)
            budget = min(max_new_tokens, available)
            remaining = deadline - monotonic()
            if budget <= 0 or remaining <= 0:
                break
            offered = schemas
            prompt = messages
            if finalizing or calls >= max_tool_calls or turn == max_turns:
                offered = {name: schema for name, schema in schemas.items() if name == submission_tool}
                prompt = [*messages, {"role": "user", "content": submission_reminder}]
            thinking_now = enable_thinking and not finalizing
            raw, text, used = _generate_turn(
                model, tokenizer, prompt, list(offered.values()), budget, remaining,
                enable_thinking=thinking_now,
                max_thinking_tokens=max_thinking_tokens,
            )
            tokens += used
            _log(generations, turn=turn, generated_tokens=used, total_generated_tokens=tokens,
                 max_new_tokens=budget, enable_thinking=thinking_now, raw=raw)
            if thinking_now:
                head = text.partition("</think>")[0]
                _log(thinking, turn=turn, complete="</think>" in text, thinking=head)
            if monotonic() >= deadline:
                break

            try:
                if thinking_now or text.lstrip().startswith("<think>"):
                    _, action = _split_thinking(text)
                else:
                    action = text.strip().removeprefix("</think>").strip()
                    if not action:
                        raise ValueError("Return a tool call or the requested program submission.")
                turn_calls = _parse_calls(action, offered)
            except ValueError as error:
                _log(events, turn=turn, action="parse", status="rejected", error=str(error))
                if (handoff_on_thinking_limit and enable_thinking and used >= budget and "</think>" not in text
                        and any(item["tool"] == "compare_grouping" for item in evidence)):
                    break
                if submission_reserve and thinking_now and used >= budget and "</think>" not in text:
                    distinct_evidence = {
                        item["arguments"].get("module", item["evidence_id"])
                        for item in evidence if item["tool"] == submission_evidence_tool
                    }
                    if len(distinct_evidence) >= submission_evidence_minimum or (
                        submission_evidence_tool is None and any(item["tool"] != "list_modules" for item in evidence)
                    ):
                        finalizing = True
                        _log(events, turn=turn, action="handoff", reason="thinking_turn_limit",
                             generated_tokens=tokens)
                _repair(messages, str(error))
                continue

            if not turn_calls:
                messages.append({"role": "assistant", "content": action})
                try:
                    result = accept(action)
                except _ERRORS as error:
                    detail = str(error)[:1000]
                    _log(events, turn=turn, action="submit", status="rejected", error=detail)
                    messages.append({"role": "user", "content": detail})
                else:
                    _log(events, turn=turn, action="submit", status="accepted", content=action)
                    return result
                continue

            messages.append({
                "role": "assistant",
                "content": action.partition("<tool_call>")[0].strip(),
                "tool_calls": [
                    {"type": "function", "function": {"name": name, "arguments": arguments}}
                    for name, arguments in turn_calls
                ],
            })
            for call_index, (name, arguments) in enumerate(turn_calls, start=1):
                _log(events, turn=turn, call_index=call_index, action="tool_call", tool=name, arguments=arguments)
                try:
                    if name == submission_tool:
                        if len(turn_calls) != 1:
                            raise ValueError("Submit the program in its own tool turn after receiving your observations.")
                        result = tools[name][1](**arguments)
                        _log(events, turn=turn, call_index=call_index, action="submit", status="accepted", tool=name)
                        return result
                    if calls >= max_tool_calls:
                        raise ValueError("Tool budget exhausted. Submit using the observations already available.")
                    if monotonic() >= deadline:
                        raise TimeoutError("Editor session deadline has elapsed.")
                    calls += 1
                    value = tools[name][1](**arguments)
                    record = {
                        "evidence_id": f"{evidence_prefix}:{len(evidence) + 1}",
                        "tool": name, "arguments": arguments, "result": value, "turn": turn,
                    }
                    payload = {"evidence_id": record["evidence_id"], "result": value}
                    if len(_tool_response(payload).encode("utf-8")) > max_result_bytes:
                        raise ValueError("Tool result exceeds the response budget. Request a smaller summary.")
                except (*_ERRORS, TypeError) as error:
                    payload = {"error": str(error)[:1000]}
                    _log(events, turn=turn, call_index=call_index, action="tool_result", status="rejected", tool=name, **payload)
                else:
                    evidence.append(record)
                    _log(events, call_index=call_index, action="tool_result", status="accepted", **record)
                messages.append({"role": "tool", "content": _tool_response(payload)})

        _log(events, action="session", status="exhausted", generated_tokens=tokens, tool_calls=calls)
    raise RuntimeError("Editor session exhausted its budget before a valid submission.")
