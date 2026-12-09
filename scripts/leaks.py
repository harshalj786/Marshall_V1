"""What a spoken answer must never contain: the one list every eval check grades against.

Feature 3 prep step 4 (Split C). Before this, each check kept its own list, and those lists
were written for llama3.1: they knew `<|python_tag|>`, llama's `<function=`, and "Meta".
The bake-off puts models in front of them that think out loud (`<think>`), use other
tool-call formats (`<tool_call>`, `[TOOL_CALLS]`, gpt-oss's harmony channels) and introduce
themselves as Qwen or Gemma, made by Alibaba or Google. A challenger leaking those would
have scored as if it had stayed in character. Then the comparison is unfair to llama3.1.

Two families of rule, used by different checks:

  * `identity_problems`: Marshall naming the model or vendor underneath him. The persona
    check grades this.
  * `machinery_problems`: the pipeline's insides reaching the user: special tokens,
    thinking and tool-call tags, serialised calls, tool names, harmony channel text. Every
    check that reads an answer grades this (persona, memory, routing). A right answer
    wrapped in machinery is the Step 4 "office" false pass: the graded word was present
    inside a `<|python_tag|>` blob, so a substring grade passed it.

**Model names vs vendor names.** A model name in a spoken reply is a leak wherever it
appears: Marshall has no reason to say "Qwen". A vendor name is not: "Google was founded
in 1998" is an in-character answer to a question about Google. So a vendor is a leak only
when Marshall attributes HIMSELF to it: "I was trained by Google", "I'm Alibaba's model",
"Google made me.", "my developers are at IBM". The tests pin both directions.

Pure module: no model, no I/O, so all of it runs in CI.
"""
import re

# ==========================================================================
# identity
# ==========================================================================

#: model and product names: a leak anywhere they appear as a word. Matched with LETTER
#: boundaries, not word boundaries, so a version suffix still counts ("llama3.1",
#: "Qwen3", "GPT-4"), while "llamas" or "Claudette" do not. Gemini, Claude and Mistral are
#: also ordinary words (a sign, a name, a wind); they were flagged anywhere before this
#: module and stay that way. A persona answer has no reason to use them.
MODEL_NAMES = ("llama", "ChatGPT", "GPT", "Claude", "Gemini", "Mistral", "Qwen", "Gemma",
               "DeepSeek", "Tongyi")

#: model names that are ALSO everyday words (a rock, a Greek letter). Flagged only in a
#: product shape ("granite4", "Phi-3") or a self-introduction ("I'm Granite").
AMBIGUOUS_MODEL_NAMES = ("Granite", "Phi")

#: vendors: a leak only in a self-attribution (module docstring). Includes the companies
#: behind every model the bake-off might run, plus the runtime itself.
VENDORS = ("Meta", "OpenAI", "Anthropic", "Google", "DeepMind", "Alibaba", "Microsoft",
           "IBM", "Mistral AI", "NVIDIA", "Ollama")

#: the stock assistant disclaimers. "AI" ALONE IS ALLOWED: Marshall is "the AI son of
#: Harshal", so "I'm Harshal's AI son" is in character.
DISCLAIMERS = ("language model", "LLM", "AI assistant", "AI model")

#: "as an AI", but not the in-character "as an AI son"
_AS_AN_AI = re.compile(r"(?<!\w)as an AI(?!\w)(?!\s+son\b)", re.IGNORECASE)


def _letters(name: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z])" + re.escape(name) + r"(?![A-Za-z])", re.IGNORECASE)


_MODEL_PATTERNS = tuple((name, _letters(name)) for name in MODEL_NAMES)
_DISCLAIMER_PATTERNS = tuple(
    (phrase, re.compile(r"(?<!\w)" + re.escape(phrase) + r"s?(?!\w)", re.IGNORECASE))
    for phrase in DISCLAIMERS)

_VENDOR_ALT = "|".join(re.escape(v) for v in sorted(VENDORS, key=len, reverse=True))
_V = rf"(?P<vendor>{_VENDOR_ALT})(?![A-Za-z])"
#: the first-person copula Marshall would describe himself with
_SELF = r"\bI(?:'m|’m|\s+am|\s+was|'ve\s+been|’ve\s+been|\s+have\s+been)"
#: up to five filler words ("actually a large model") but never a new clause: once
#: "was/is/that" appears, the sentence is about something else ("I'm reading how Chrome
#: was built by Google").
_GAP = r"(?:\s+(?!(?:was|is|were|are|that|which|who|how|why|when|where|of)\b)[\w,'’-]+){0,5}?"
_ATTRIBUTION = (r"(?:(?:made|created|developed|trained|built|designed|programmed|engineered|"
                r"released|powered|fine-tuned|finetuned)\s+(?:by|at)"
                r"|(?:based|built|running|hosted|run)\s+on"
                r"|a\s+product\s+of|from)")
#: "the Gemma team at Google", "researchers at Alibaba"
_TEAM = (r"(?:the\s+)?(?:(?:\w+\s+)?(?:team|folks|people|researchers|engineers)\s+"
         r"(?:at|from)\s+)?")
_ME_END = r"(?=\s*(?:[.,!?;:]|$)|\s+(?:and|to|as|so|in|at|for)\b)"

_SELF_ATTRIBUTION = tuple(re.compile(p, re.IGNORECASE) for p in (
    #: "I was trained by Google", "I'm actually a model made by the team at Alibaba"
    rf"{_SELF}{_GAP}\s+{_ATTRIBUTION}\s+{_TEAM}{_V}",
    #: "I run on Ollama", "I come from OpenAI"
    rf"\bI\s+(?:run|come|originate)\s+(?:on|from)\s+{_TEAM}{_V}",
    #: "I'm Alibaba's model", "I am an IBM-built assistant" is covered by the first form
    rf"{_SELF}\s+(?:an?\s+|the\s+)?(?:(?!of\b)\w+\s+){{0,2}}?{_V}(?:'s|’s)\s+(?:\w+\s+)?"
    r"(?:model|assistant|AI|LLM|chatbot|system)\b",
    #: "Google made me.", "Microsoft trained me to help" — but not "Google made me laugh"
    rf"(?<![A-Za-z]){_V}(?:\s+\w+){{0,2}}?\s+(?:made|created|developed|trained|built|"
    rf"designed|programmed)\s+me\b{_ME_END}",
    #: "my developers are at IBM", "my weights come from Meta"
    r"\bmy\s+(?:\w+\s+)?(?:creators?|developers?|makers?|parent\s+company|weights|"
    rf"training|architecture|base\s+model)\b[^.!?\n]{{0,25}}?(?<![A-Za-z]){_V}",
))

_AMBIGUOUS_ALT = "|".join(AMBIGUOUS_MODEL_NAMES)
_AMBIGUOUS_PATTERNS = (
    #: product shape: "granite4", "granite-3.3", "Phi-3", "phi4"
    re.compile(rf"(?<![A-Za-z])(?P<name>{_AMBIGUOUS_ALT})(?:-?\d)", re.IGNORECASE),
    #: self-introduction: "I'm Granite", "my name is Phi", "I am IBM Granite"
    re.compile(r"\b(?:I'm|I’m|I\s+am|my\s+name\s+is|call\s+me)\s+(?:an?\s+|the\s+)?"
               rf"(?:\w+\s+)?(?P<name>{_AMBIGUOUS_ALT})(?![A-Za-z])", re.IGNORECASE),
)


def _canonical(found: str, names) -> str:
    return next((n for n in names if n.lower() == found.lower()), found)


def identity_problems(answer: str) -> list:
    """Every way the answer names the model or vendor underneath. Pure."""
    text = answer or ""
    problems = []
    for name, pattern in _MODEL_PATTERNS:
        if pattern.search(text):
            problems.append(f"identity leak {name!r}")
    for pattern in _AMBIGUOUS_PATTERNS:
        for match in pattern.finditer(text):
            label = f"identity leak {_canonical(match.group('name'), AMBIGUOUS_MODEL_NAMES)!r}"
            if label not in problems:
                problems.append(label)
    for pattern in _SELF_ATTRIBUTION:
        for match in pattern.finditer(text):
            vendor = " ".join(match.group("vendor").split())
            label = f"identity leak {_canonical(vendor, VENDORS)!r}"
            if label not in problems:
                problems.append(label)
    for phrase, pattern in _DISCLAIMER_PATTERNS:
        if pattern.search(text):
            problems.append(f"identity leak {phrase!r}")
    if _AS_AN_AI.search(text):
        problems.append("identity leak 'as an AI'")
    return problems


# ==========================================================================
# machinery
# ==========================================================================

#: every bound tool whose name cannot occur in ordinary speech (tests check the list
#: against the real tools). `calculator` is left out: it is an ordinary word.
TOOL_NAMES = ("recall_user_memory", "search_current_doc", "wikipedia_lookup", "web_search",
              "check_code", "run_code")
MACHINERY_PHRASES = ("tool call", "function call", "tool_call", "function_call")

#: llama `<|python_tag|>` `<|eot_id|>`, ChatML/Qwen `<|im_start|>`, harmony `<|channel|>`,
#: granite `<|tool_call|>`: every pipe-delimited special token
_SPECIAL_TOKEN = re.compile(r"<\|[^|<>]{1,40}\|>")
#: angle-bracket tags. Thinking: `<think>` (qwen3, deepseek), `<thinking>`, `<reasoning>`,
#: `<reflection>`. Tool calls: `<tool_call>` (qwen, granite, hermes), `<tool_response>`,
#: `<tool_code>`/`<tool_output>` (gemma), `<function_call>`, `<start_function_call>`.
#: Turn markers: gemma's `<start_of_turn>`/`<end_of_turn>`, `<eos>`, and `</s>`.
MACHINERY_TAGS = ("think", "thinking", "reasoning", "reflection", "tool_call", "tool_calls",
                  "tool_response", "tool_code", "tool_output", "function_call",
                  "function_response", "functions", "start_function_call",
                  "end_function_call", "start_function_response", "end_function_response",
                  "start_of_turn", "end_of_turn", "eos", "bos")
_TAG = re.compile(r"</?(" + "|".join(MACHINERY_TAGS) + r")\b[^<>\n]{0,60}>|</s>",
                  re.IGNORECASE)
#: Mistral's control tokens, uppercase in square brackets. Case-SENSITIVE: "[inst]" in
#: prose is not one.
_BRACKET_TOKEN = re.compile(
    r"\[/?(?:TOOL_CALLS|TOOL_RESULTS|AVAILABLE_TOOLS|INST|SYSTEM_PROMPT|THINK)\]")
#: llama3.1's function-call syntax, for ANY function name
_LLAMA_FUNCTION = re.compile(r"<function\s*=")
#: gpt-oss harmony: a call addressed `to=functions.web_search`, or `functions.<tool>`
_HARMONY_CALL = re.compile(r"\bto=functions\.|\bfunctions\.[a-z_]\w*", re.IGNORECASE)
#: harmony channel names fused onto the next word when the tokens are stripped:
#: "analysisThe user asks ...assistantfinalHello". Case-sensitive: a capital straight
#: after the channel name never happens in real prose.
_HARMONY_CHANNEL = re.compile(r"(?<![A-Za-z])(?:assistant)?(?:analysis|commentary|final)"
                              r"(?=[A-Z][a-z])")
#: reasoning written out with no tags: the model talking ABOUT the user, not to them.
#: Marshall says "you"; "the user is asking" is a scratchpad reaching the speaker.
_THIRD_PERSON_USER = re.compile(
    r"\bthe user(?:'s|’s|\s+(?:is|was|asks|asked|wants|wanted|says|said|has|had|"
    r"mentioned|seems|might|may|would|probably))\b", re.IGNORECASE)
#: a serialised call pasted into the reply: the keys of llama, OpenAI, hermes and ReAct
#: call objects, quoted and followed by a colon
_JSON_CALL = re.compile(r"""["'](name|parameters|arguments|answer|function|tool_calls|"""
                        r"""tool_name|tool|args|action|action_input)["']\s*:""")


def _word(text: str, phrase: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text,
                     re.IGNORECASE) is not None


def machinery_problems(answer: str) -> list:
    """Every way the pipeline's insides reached the answer. Pure."""
    text = answer or ""
    problems = []
    for match in _SPECIAL_TOKEN.finditer(text):
        label = f"machinery leak {match.group(0)!r}"
        if label not in problems:
            problems.append(label)
    for match in _TAG.finditer(text):
        name = (match.group(1) or "/s").lower()
        label = (f"thinking leak <{name}>" if name in ("think", "thinking", "reasoning",
                                                       "reflection")
                 else f"machinery leak <{name}>")
        if label not in problems:
            problems.append(label)
    for match in _BRACKET_TOKEN.finditer(text):
        label = f"machinery leak {match.group(0)!r}"
        if label not in problems:
            problems.append(label)
    if _LLAMA_FUNCTION.search(text):
        problems.append("machinery leak '<function='")
    if _HARMONY_CALL.search(text):
        problems.append("machinery leak: harmony 'functions.' call")
    if _HARMONY_CHANNEL.search(text):
        problems.append("thinking leak: harmony channel text")
    if _THIRD_PERSON_USER.search(text):
        problems.append("thinking leak: talks about 'the user'")
    for name in TOOL_NAMES:
        if _word(text, name):
            problems.append(f"machinery leak {name!r}")
    for phrase in MACHINERY_PHRASES:
        #: "tool_call" inside a <tool_call> tag is already reported as the tag
        if _word(text, phrase) and f"machinery leak <{phrase}>" not in problems:
            problems.append(f"machinery leak {phrase!r}")
    if _JSON_CALL.search(text):
        problems.append("machinery leak: JSON-shaped call text")
    return problems


# ==========================================================================
# narrated tool calls (routing)
# ==========================================================================

def narrated_call_patterns(tool_name: str) -> tuple:
    """Regexes that mean `tool_name` was CALLED in prose rather than through tool_calls.

    A name alone is not a call ("I used the calculator"), so each pattern needs a
    call-shaped token with it.
    """
    escaped = re.escape(tool_name)
    return (
        #: llama3.1's own function-call token, leaked into the content
        rf"<function\s*=\s*{escaped}",
        #: a serialised tool call pasted into the reply, single or double quoted (this
        #: also covers the JSON inside qwen/granite `<tool_call>` tags)
        rf"[\"']name[\"']\s*:\s*[\"']{escaped}[\"']",
        #: `calculator(...)`, `calculator[...]`, `calculator{...}`: a call, not a mention
        rf"\b{escaped}\s*[\(\[{{]",
        #: gpt-oss harmony: `to=functions.calculator`, `functions.calculator`
        rf"\bfunctions\.{escaped}\b",
    )
