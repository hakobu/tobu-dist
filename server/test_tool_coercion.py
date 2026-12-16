"""Schema-geführte Koerzierung für Tool-Call-Argumente (Qwen-XML, Streaming, JSON-Tool-Calls, Voice-Live).

Prüft u. a. den opencode-2-Fall `automation_create` (anyOf / oneOf / $ref / verschachtelte Objekte mit
escaped Code-Strings), doppelt-kodierte JSON-Strings, gemischte Unions und Streaming-Präfix-Gleichheit.
"""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import api  # noqa: E402
import chat  # noqa: E402
import server  # noqa: E402
try:
    import voice_live  # noqa: E402
except ModuleNotFoundError:
    voice_live = None  # optional; not bundled in standalone tobu-dist


AUTOMATION_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "automation_create",
            "description": "Create an automation with trigger and action",
            "parameters": {
                "type": "object",
                "$defs": {
                    "CronTrigger": {
                        "type": "object",
                        "properties": {
                            "type": {"const": "cron"},
                            "schedule": {"type": "string"},
                            "jitterSec": {"type": "integer"},
                        },
                        "required": ["type", "schedule"],
                    },
                    "WebhookTrigger": {
                        "type": "object",
                        "properties": {
                            "type": {"const": "webhook"},
                            "path": {"type": "string"},
                            "headers": {"type": "object"},
                        },
                        "required": ["type", "path"],
                    },
                    "ScriptAction": {
                        "type": "object",
                        "properties": {
                            "type": {"const": "script"},
                            "code": {"type": "string"},
                            "timeoutMs": {"type": "integer"},
                            "env": {"type": "object"},
                        },
                        "required": ["type", "code"],
                    },
                    "PromptAction": {
                        "type": "object",
                        "properties": {
                            "type": {"const": "prompt"},
                            "prompt": {"type": "string"},
                        },
                        "required": ["type", "prompt"],
                    },
                    "TagItem": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                            "weight": {"type": "number"},
                            "active": {"type": "boolean"},
                        },
                        "required": ["key"],
                    },
                },
                "properties": {
                    "name": {"type": "string"},
                    "enabled": {"type": "boolean"},
                    "trigger": {
                        "anyOf": [
                            {"$ref": "#/$defs/CronTrigger"},
                            {"$ref": "#/$defs/WebhookTrigger"},
                        ]
                    },
                    "action": {
                        "oneOf": [
                            {"$ref": "#/$defs/ScriptAction"},
                            {"$ref": "#/$defs/PromptAction"},
                        ]
                    },
                    "tags": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/TagItem"},
                    },
                    "note": {"type": ["string", "null"]},
                    "extra": {"anyOf": [{"type": "string"}, {"type": "object"}]},
                },
                "required": ["name", "trigger", "action"],
            },
        },
    }
]


def _xml_call(name: str, items: list[tuple[str, str]]) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in items)
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class TestToolCoercion(unittest.TestCase):
    def test_xml_anyof_ref_nested_escaped_code_nonstream_and_stream(self) -> None:
        code = 'const cfg = JSON.parse("{\\"ok\\": true}");\nconsole.log("hi\\nworld");'
        trigger_obj = {"type": "cron", "schedule": "0 8 * * *", "jitterSec": 15}
        action_obj = {"type": "script", "code": code, "timeoutMs": 5000, "env": {"FOO": "bar"}}
        text = _xml_call(
            "automation_create",
            [
                ("name", "Morning Check"),
                ("enabled", "true"),
                ("trigger", json.dumps(trigger_obj, ensure_ascii=False)),
                ("action", json.dumps(action_obj, ensure_ascii=False)),
                ("tags", json.dumps([{"key": "ops", "weight": 1.5, "active": True}])),
            ],
        )

        # 1) chat.parse
        parsed = chat.parse(text, AUTOMATION_TOOLS, thinking=False)
        self.assertEqual(len(parsed["tool_calls"]), 1)
        args = json.loads(parsed["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["name"], "Morning Check")
        self.assertIs(args["enabled"], True)
        self.assertEqual(args["trigger"], trigger_obj)
        self.assertEqual(args["action"], action_obj)
        self.assertIsInstance(args["action"]["code"], str)
        self.assertEqual(args["action"]["code"], code)
        self.assertEqual(args["tags"], [{"key": "ops", "weight": 1.5, "active": True}])

        # 2) Splitter non-streaming & streaming across random chunk sizes (OpenAI + Anthropic)
        req = api.Req.__new__(api.Req)
        for k, v in {"tools": AUTOMATION_TOOLS, "stream": True, "include_usage": False, "thinking": False}.items():
            setattr(req, k, v)
        mismatches_before = api.STREAM_MISMATCH[0]
        rng = random.Random(42)
        for _ in range(30):
            sp = api.Splitter(AUTOMATION_TOOLS, thinking=False, stream_args=True)
            evs = []
            i = 0
            while i < len(text):
                step = rng.randint(1, 11)
                evs += sp.feed(text[i:i + step])
                i += step
            evs += sp.finish()
            self.assertIsNone(sp.malformed)
            calls = [x for k, x in evs if k == "tool"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["input"], args)

            # Reassemble streamed OpenAI deltas
            oa = api.OpenAIOut("m", req)
            oa_args = ""
            for k, x in evs:
                for line in oa.event(k, x).decode().splitlines():
                    if line.startswith("data:"):
                        for tc in json.loads(line[5:])["choices"][0]["delta"].get("tool_calls") or []:
                            oa_args += tc["function"].get("arguments", "")
            self.assertEqual(json.loads(oa_args), args)

            # Reassemble streamed Anthropic input_json_delta
            an = api.AnthropicOut("m", req)
            an_args = ""
            for k, x in evs:
                for line in an.event(k, x).decode().splitlines():
                    if line.startswith("data:"):
                        d = json.loads(line[5:])
                        if d.get("type") == "content_block_delta" and d["delta"]["type"] == "input_json_delta":
                            an_args += d["delta"]["partial_json"]
            self.assertEqual(json.loads(an_args), args)
        self.assertEqual(api.STREAM_MISMATCH[0], mismatches_before)

    def test_xml_double_encoded_json_strings_and_nested_string_code_preserved(self) -> None:
        # Model double-encoded trigger & action as JSON strings, AND action.code itself contains valid JSON
        code_that_looks_like_json = '{"keep_me": "as_string", "n": 1}'
        trigger_str = json.dumps({"type": "cron", "schedule": "*/5 * * * *"})
        action_str = json.dumps({
            "type": "script",
            "code": code_that_looks_like_json,
            "timeoutMs": "2500",
            "env": json.dumps({"MODE": "prod"}),
        })
        text = _xml_call(
            "automation_create",
            [
                ("name", '{"not_an_object": true}'),
                ("trigger", json.dumps(trigger_str)),   # double-quoted JSON string!
                ("action", json.dumps(action_str)),     # double-quoted JSON string with nested stringified env/timeoutMs!
            ],
        )

        parsed = chat.parse(text, AUTOMATION_TOOLS, thinking=False)
        args = json.loads(parsed["tool_calls"][0]["function"]["arguments"])
        # Pure string fields NEVER get parsed even if they contain valid JSON
        self.assertEqual(args["name"], '{"not_an_object": true}')
        self.assertEqual(args["trigger"], {"type": "cron", "schedule": "*/5 * * * *"})
        self.assertEqual(args["action"]["type"], "script")
        self.assertEqual(args["action"]["code"], code_that_looks_like_json)
        self.assertIsInstance(args["action"]["code"], str)
        self.assertEqual(args["action"]["timeoutMs"], 2500)
        self.assertEqual(args["action"]["env"], {"MODE": "prod"})

        # Streaming must match non-streaming identically
        sp = api.Splitter(AUTOMATION_TOOLS, thinking=False, stream_args=True)
        evs = sp.feed(text) + sp.finish()
        calls = [x for k, x in evs if k == "tool"]
        self.assertEqual(calls[0]["input"], args)

    def test_json_tool_call_path_coerces_stringified_objects(self) -> None:
        code = 'function run() { return "{\\"nested\\": 42}"; }'
        payload = {
            "name": "automation_create",
            "arguments": {
                "name": "Nightly",
                "enabled": "false",
                "trigger": json.dumps({"type": "webhook", "path": "/hook", "headers": json.dumps({"X-Key": "1"})}),
                "action": json.dumps({"type": "script", "code": code, "timeoutMs": "3000"}),
                "tags": json.dumps([json.dumps({"key": "t1", "weight": "2.5", "active": "true"})]),
            },
        }
        text = f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>"

        # chat.parse
        parsed = chat.parse(text, AUTOMATION_TOOLS, thinking=False)
        self.assertEqual(len(parsed["tool_calls"]), 1)
        args = json.loads(parsed["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["name"], "Nightly")
        self.assertIs(args["enabled"], False)
        self.assertEqual(args["trigger"], {"type": "webhook", "path": "/hook", "headers": {"X-Key": "1"}})
        self.assertEqual(args["action"], {"type": "script", "code": code, "timeoutMs": 3000})
        self.assertEqual(args["tags"], [{"key": "t1", "weight": 2.5, "active": True}])

        # Splitter (streaming + non-streaming) + malformed check
        for stream_args in (False, True):
            sp = api.Splitter(AUTOMATION_TOOLS, thinking=False, stream_args=stream_args)
            evs = sp.feed(text[:25]) + sp.feed(text[25:]) + sp.finish()
            self.assertIsNone(sp.malformed)
            calls = [x for k, x in evs if k == "tool"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["input"], args)

        # Unknown tool in JSON tool_call is still reported as unknown tool
        bad = '<tool_call>\n{"name": "nope", "arguments": {}}\n</tool_call>'
        sp_bad = api.Splitter(AUTOMATION_TOOLS, thinking=False, stream_args=False)
        sp_bad.feed(bad)
        sp_bad.finish()
        self.assertIn("unknown tool", sp_bad.malformed or "")

    def test_mixed_unions_and_cyclic_ref_safety(self) -> None:
        text = _xml_call(
            "automation_create",
            [
                ("name", "Mixed"),
                ("trigger", '{"type": "cron", "schedule": "* * * * *"}'),
                ("action", '{"type": "prompt", "prompt": "say hi"}'),
                ("note", "null"),
                ("extra", '{"k": 1}'),
            ],
        )
        sp = api.Splitter(AUTOMATION_TOOLS, thinking=False, stream_args=True)
        evs = sp.feed(text) + sp.finish()
        args = [x["input"] for k, x in evs if k == "tool"][0]
        self.assertIsNone(args["note"])
        self.assertEqual(args["extra"], {"k": 1})

        # For type: ["string", "null"], a numeric text stays a string (integer not allowed)
        text2 = _xml_call(
            "automation_create",
            [
                ("name", "Mixed2"),
                ("trigger", '{"type": "cron", "schedule": "* * * * *"}'),
                ("action", '{"type": "prompt", "prompt": "say hi"}'),
                ("note", "123"),
                ("extra", "plain string"),
            ],
        )
        args2 = json.loads(chat.parse(text2, AUTOMATION_TOOLS, thinking=False)["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args2["note"], "123")
        self.assertEqual(args2["extra"], "plain string")

        # Recursive $ref tree (4 levels: object `next` + array `children`) coerces all depths,
        # while pure-string `label` stays untouched at every depth and direct self-$ref cycles terminate.
        tree_tools = [{
            "type": "function",
            "function": {
                "name": "tree_op",
                "parameters": {
                    "type": "object",
                    "$defs": {
                        "Node": {
                            "type": "object",
                            "properties": {
                                "val": {"type": "integer"},
                                "flag": {"type": "boolean"},
                                "label": {"type": "string"},
                                "next": {"$ref": "#/$defs/Node"},
                                "children": {
                                    "allOf": [
                                        {"type": "array"},
                                        {"items": {"$ref": "#/$defs/Node"}},
                                    ]
                                },
                            },
                        },
                        "SelfLoop": {"$ref": "#/$defs/SelfLoop"},
                    },
                    "properties": {
                        "root": {"$ref": "#/$defs/Node"},
                        "loop": {"$ref": "#/$defs/SelfLoop"},
                    },
                },
            },
        }]
        tree_payload = {
            "val": "0",
            "flag": "true",
            "label": "123",
            "next": json.dumps({
                "val": "1",
                "flag": "false",
                "label": '{"keep":1}',
                "children": [
                    json.dumps({
                        "val": "2",
                        "flag": "true",
                        "next": json.dumps({
                            "val": "3",
                            "flag": "false",
                            "label": "true",
                        }),
                    })
                ],
            }),
        }
        txt_c = _xml_call("tree_op", [("root", json.dumps(tree_payload)), ("loop", '{"x": 1}')])
        got_c = json.loads(chat.parse(txt_c, tree_tools, thinking=False)["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(
            got_c["root"],
            {
                "val": 0,
                "flag": True,
                "label": "123",
                "next": {
                    "val": 1,
                    "flag": False,
                    "label": '{"keep":1}',
                    "children": [
                        {
                            "val": 2,
                            "flag": True,
                            "next": {
                                "val": 3,
                                "flag": False,
                                "label": "true",
                            },
                        }
                    ],
                },
            },
        )
        # Direct $ref cycle terminates safely
        self.assertEqual(got_c["loop"], '{"x": 1}')

    def test_tools_need_json_esc_detects_anyof_and_ref_objects(self) -> None:
        self.assertTrue(server._tools_need_json_esc(AUTOMATION_TOOLS))
        str_only = [{
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}},
            },
        }]
        self.assertFalse(server._tools_need_json_esc(str_only))

    @unittest.skipIf(voice_live is None, "voice_live is not bundled in standalone tobu-dist")
    def test_voice_live_xml_client_tool_coercion_with_anyof_ref(self) -> None:
        _, names, ptypes, canonical = voice_live._format_client_tools_prompt(AUTOMATION_TOOLS)
        text = _xml_call(
            "automation_create",
            [
                ("name", "VoiceJob"),
                ("trigger", '{"type": "cron", "schedule": "0 9 * * *"}'),
                ("action", '{"type": "script", "code": "console.log(\\"ok\\")"}'),
            ],
        )
        clean, found = voice_live._extract_live_tool_calls(text, names, ptypes, canonical)
        self.assertEqual(clean.strip(), "")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0][0], "automation_create")
        args = json.loads(found[0][1])
        self.assertEqual(args["trigger"], {"type": "cron", "schedule": "0 9 * * *"})
        self.assertEqual(args["action"], {"type": "script", "code": 'console.log("ok")'})


if __name__ == "__main__":
    unittest.main()
