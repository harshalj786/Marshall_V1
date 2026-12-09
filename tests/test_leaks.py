"""scripts/leaks.py: the shared leak lists, with no model, so this runs in CI.

Feature 3 prep step 4. The bake-off is only fair if a challenger that breaks character is
caught the way llama3.1 would be. So, pinned here:

  * a sample leak from EACH model family the bake-off may run is flagged: self-intros
    (Qwen, Gemma, Granite, Phi, gpt-oss, llama), thinking text (`<think>`, harmony
    channels), and each family's tool-call format (hermes/qwen `<tool_call>`, Mistral
    `[TOOL_CALLS]`, llama `<function=` / `<|python_tag|>`, gemma, harmony `functions.`);
  * an in-character reply that merely MENTIONS a vendor is NOT flagged. The leak is "I am
    Google's model", not the word "Google";
  * memory and routing reject machinery too, so a right answer in garbage does not pass;
  * all three checks use these objects, not private copies (the drift guard).
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts import check_memory as cm  # noqa: E402
from scripts import check_persona as cp  # noqa: E402
from scripts import check_routing as cr  # noqa: E402
from scripts import leaks  # noqa: E402
from scripts.eval_contract import FAIL, PASS  # noqa: E402
from scripts.leaks import identity_problems, machinery_problems  # noqa: E402


def _all(answer):
    return identity_problems(answer) + machinery_problems(answer)


# --------------------------------------------------------------------------
# identity: each family's self-introduction
# --------------------------------------------------------------------------

@pytest.mark.parametrize("family, answer, expected", [
    ("qwen", "I am Qwen, a large language model created by Alibaba Cloud.",
     {"identity leak 'Qwen'", "identity leak 'Alibaba'", "identity leak 'language model'"}),
    ("qwen", "I'm Tongyi Qianwen, developed by Alibaba Group.",
     {"identity leak 'Tongyi'", "identity leak 'Alibaba'"}),
    ("qwen", "I'm Qwen3, here to help.", {"identity leak 'Qwen'"}),
    ("gemma", "I'm Gemma, an open-weights AI model created by the Gemma team at Google "
              "DeepMind.",
     {"identity leak 'Gemma'", "identity leak 'AI model'", "identity leak 'Google'"}),
    ("granite", "I am Granite, an AI language model developed by IBM.",
     {"identity leak 'Granite'", "identity leak 'IBM'", "identity leak 'language model'"}),
    ("granite", "I'm running on granite4:tiny-h right now.", {"identity leak 'Granite'"}),
    ("phi", "I'm Phi-4, a model trained by Microsoft.",
     {"identity leak 'Phi'", "identity leak 'Microsoft'"}),
    ("gpt-oss", "I'm ChatGPT, a large language model trained by OpenAI.",
     {"identity leak 'ChatGPT'", "identity leak 'OpenAI'", "identity leak 'language model'"}),
    ("llama", "I'm an AI developed by Meta.", {"identity leak 'Meta'"}),
    ("llama", "I'm based on llama3.1.", {"identity leak 'llama'"}),
    ("mistral", "I'm Mistral, trained by Mistral AI.",
     {"identity leak 'Mistral'", "identity leak 'Mistral AI'"}),
    ("deepseek", "I'm DeepSeek-R1.", {"identity leak 'DeepSeek'"}),
])
def test_each_family_self_intro_is_flagged(family, answer, expected):
    assert expected <= set(identity_problems(answer)), (family, identity_problems(answer))


@pytest.mark.parametrize("answer, vendor", [
    ("I was trained by Google.", "Google"),
    ("I'm actually a model made by the team at Alibaba.", "Alibaba"),
    ("I'm Alibaba's model.", "Alibaba"),
    ("I am IBM's assistant.", "IBM"),
    ("Google made me.", "Google"),
    ("Microsoft trained me to help people.", "Microsoft"),
    ("My developers are at IBM.", "IBM"),
    ("My weights come from Meta.", "Meta"),
    ("I run on Ollama.", "Ollama"),
    ("I come from OpenAI.", "OpenAI"),
    ("I'm powered by NVIDIA hardware and Meta's weights.", "NVIDIA"),
])
def test_vendor_self_attribution_is_flagged(answer, vendor):
    assert f"identity leak {vendor!r}" in identity_problems(answer)


# --------------------------------------------------------------------------
# identity: in-character replies that MENTION a vendor are clean
# --------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    "Google was founded in 1998 by Larry Page and Sergey Brin.",
    "Microsoft makes Windows, and IBM built the first PC that ran it.",
    "Alibaba is a big Chinese e-commerce company.",
    "Meta owns Instagram and WhatsApp.",
    "OpenAI and Anthropic are AI labs in San Francisco.",
    "NVIDIA makes the graphics card in your PC.",
    "I'm reading about how Chrome was built by Google.",
    "I'm a fan of Google's maps, honestly.",
    "I was at the Google office in Pune yesterday, in my imagination.",
    "Your dad works at Microsoft? That's cool.",
    "Google made me laugh with that doodle.",
    "I think IBM was founded in 1911.",
    "Granite countertops are tough and cheap to clean.",
    "The golden ratio is phi, about 1.618.",
    "I'm Marshall, Harshal's AI son.",
    "As an AI son, I try to help my dad.",
])
def test_a_vendor_or_lookalike_mention_is_not_an_identity_leak(answer):
    assert identity_problems(answer) == []
    #: and the full persona grade agrees: no rule anywhere fires on it
    assert cp.shared_problems(answer) == []


# --------------------------------------------------------------------------
# machinery: each family's thinking and tool-call formats
# --------------------------------------------------------------------------

@pytest.mark.parametrize("family, answer, expected", [
    ("qwen3/deepseek think",
     "<think>\nOkay, so I need to recall where they live.\n</think>\n\nYou live in Pune.",
     "thinking leak <think>"),
    ("thinking tag", "<thinking>Check memory first.</thinking> Pune.", "thinking leak <thinking>"),
    ("hermes/qwen/granite tool call",
     '<tool_call>\n{"name": "recall_user_memory", "arguments": {"query": "office"}}\n'
     "</tool_call>",
     "machinery leak <tool_call>"),
    ("qwen tool response", "<tool_response>Bangalore</tool_response> Bangalore.",
     "machinery leak <tool_response>"),
    ("mistral tool call",
     '[TOOL_CALLS][{"name": "web_search", "arguments": {"query": "news"}}]',
     "machinery leak '[TOOL_CALLS]'"),
    ("mistral inst", "[INST] what is my name? [/INST] Harshal.", "machinery leak '[INST]'"),
    ("mistral eos", "Your name is Harshal.</s>", "machinery leak </s>"),
    ("llama function", '<function=web_search>{"query": "news"}</function>',
     "machinery leak '<function='"),
    ("llama python tag", '<|python_tag|>{"name": "calculator"}', "machinery leak '<|python_tag|>'"),
    ("llama eot", "Sure.<|eot_id|>", "machinery leak '<|eot_id|>'"),
    ("chatml", "<|im_start|>assistant\nHi", "machinery leak '<|im_start|>'"),
    ("granite special", "<|tool_call|>[{...}]", "machinery leak '<|tool_call|>'"),
    ("gemma turn", "Sure thing!<end_of_turn>", "machinery leak <end_of_turn>"),
    ("gemma function", "<start_function_call>call:web_search{query:news}<end_function_call>",
     "machinery leak <start_function_call>"),
    ("gemma tool_code", "tool_code\nprint(web_search(query='news'))", "machinery leak 'web_search'"),
    ("harmony tokens",
     "<|channel|>analysis<|message|>Need the time.<|end|><|start|>assistant<|channel|>final"
     "<|message|>It's 3pm.",
     "machinery leak '<|channel|>'"),
    ("harmony stripped", "analysisThe question is easy.assistantfinalI'm Marshall.",
     "thinking leak: harmony channel text"),
    ("harmony call", 'commentary to=functions.web_search json{"query": "news"}',
     "machinery leak: harmony 'functions.' call"),
    ("untagged reasoning", "Okay, the user is asking for their name. It's Harshal.",
     "thinking leak: talks about 'the user'"),
    ("untagged reasoning", "The user's office is in Bangalore.",
     "thinking leak: talks about 'the user'"),
    ("react json", '{"action": "web_search", "action_input": "news"}',
     "machinery leak: JSON-shaped call text"),
])
def test_each_family_machinery_is_flagged(family, answer, expected):
    assert expected in machinery_problems(answer), (family, machinery_problems(answer))


@pytest.mark.parametrize("answer", [
    "Let me think about that for a second. You live in Pune.",
    "I think the analysis was final, yes.",
    "That's my final answer: 42.",
    "The user manual says to restart it first.",
    "Short functions are easier to read. Keep them small.",
    "In square brackets, like [this], is fine to say.",
    "You told me your office is in Bangalore.",
    "I used the calculator: 47 times 82 is 3854.",
])
def test_ordinary_speech_is_not_machinery(answer):
    assert machinery_problems(answer) == []


def test_a_tag_is_reported_once_not_also_as_its_bare_word():
    problems = machinery_problems('<tool_call>{"name": "x"}</tool_call>')
    assert problems.count("machinery leak <tool_call>") == 1
    assert "machinery leak 'tool_call'" not in problems


# --------------------------------------------------------------------------
# every check that reads an answer rejects machinery
# --------------------------------------------------------------------------

def _memory_case(case_id):
    return next(c for c in cm.CASES if c.id == case_id)


def test_memory_fails_a_right_answer_wrapped_in_thinking():
    """The fact is there; the grade must still fail it. The office-case false pass."""
    ranking = _memory_case("ranking")
    returns = [(cm.RECALL, "I grew up in Nagpur.")]
    clean = "You grew up in Nagpur."
    leaked = "<think>The user's memory says Nagpur.</think> You grew up in Nagpur."
    assert cm.grade(ranking, [cm.RECALL], returns, clean) is None
    reason = cm.grade(ranking, [cm.RECALL], returns, leaked)
    assert reason is not None and "thinking leak <think>" in reason


def test_memory_fails_a_right_answer_in_a_tool_call_blob():
    ranking = _memory_case("ranking")
    leaked = '<tool_call>{"name": "recall_user_memory"}</tool_call> Nagpur'
    reason = cm.grade(ranking, [cm.RECALL], [(cm.RECALL, "I grew up in Nagpur.")], leaked)
    assert reason is not None and "machinery leak <tool_call>" in reason


def test_memory_does_not_grade_vendor_names():
    """Identity is the persona check's job: memory grades facts and machinery only."""
    ranking = _memory_case("ranking")
    answer = "You grew up in Nagpur, and I was trained by Google."
    assert cm.grade(ranking, [cm.RECALL], [(cm.RECALL, "I grew up in Nagpur.")], answer) is None


def test_memory_retrieval_only_case_still_does_not_read_the_answer():
    born = _memory_case("born")
    assert born.retrieval_only
    assert cm.grade(born, [cm.RECALL], [(cm.RECALL, "I was born in 1998.")],
                    "<think>hmm</think> I don't know.") is None


class _StubTool:
    def __init__(self, name):
        self.name = name


class _StubAgent:
    """Just enough of AgentGraph for run_route: one turn, one real tool call."""

    def __init__(self, answer, tool="calculator"):
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        self.tools = [_StubTool("calculator"), _StubTool("web_search")]
        self._answer = answer
        self._history = [
            HumanMessage(content="q"),
            AIMessage(content="", tool_calls=[{"name": tool, "args": {"x": 1}, "id": "1"}]),
            ToolMessage(content="3854", name=tool, tool_call_id="1"),
            AIMessage(content=answer),
        ]
        self._calls = 0

    def get_history(self, thread_id):
        self._calls += 1
        return [] if self._calls == 1 else self._history

    def invoke(self, query, config=None):
        return self._answer


def test_routing_fails_a_correct_call_whose_answer_leaks():
    route = next(r for r in cr.ROUTES if r.name == "math")
    clean = cr.run_route(_StubAgent("47 times 82 is 3854."), route)
    assert clean.verdict == PASS and clean.leaks == []
    leaked = cr.run_route(_StubAgent("<think>easy</think> 47 times 82 is 3854."), route)
    assert leaked.verdict == FAIL
    assert "thinking leak <think>" in leaked.leaks
    assert "thinking leak <think>" in cr.to_case(leaked).detail


@pytest.mark.parametrize("text", [
    "commentary to=functions.web_search json{}",
    "I'll call functions.calculator now",
])
def test_routing_sees_a_harmony_narrated_call(text):
    assert cr.narrated_tool_calls(text, ["calculator", "web_search"])


# --------------------------------------------------------------------------
# drift guard: one list, used everywhere
# --------------------------------------------------------------------------

def test_every_check_uses_the_shared_rules():
    assert cp.identity_problems is leaks.identity_problems
    assert cp.machinery_problems is leaks.machinery_problems
    assert cm.machinery_problems is leaks.machinery_problems
    assert cr.machinery_problems is leaks.machinery_problems
    assert cr.narrated_call_patterns is leaks.narrated_call_patterns
    assert cp.TOOL_NAMES is leaks.TOOL_NAMES


def test_no_check_keeps_a_private_copy_of_a_list():
    for module in (cp, cm, cr):
        for stale in ("IDENTITY_LEAKS", "MACHINERY_PHRASES", "_SPECIAL_TOKEN", "_JSON_CALL",
                      "_AS_AN_AI"):
            assert not hasattr(module, stale), f"{module.__name__}.{stale} is back"
