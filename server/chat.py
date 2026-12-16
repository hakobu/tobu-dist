"""Chat-Vorlage und Antwort-Parser wie llama-server --jinja, für Qwen3.5 (und Bonsai 2, gleiches Vokabular).

render(): OpenAI-Nachrichten + Tools -> Prompt-Text wie die offizielle Vorlage aus ggml-org/llama.cpp
(`templates/Qwen3.5-4B.jinja`, models/templates). render = render_py (reines Python, kein jinja2 auf g1);
render_jinja rendert über die echte Vorlage und dient als Referenz (test_jf.py: alle E2-Turns byte-gleich). Tool-Call-Argumente kommen als JSON-String und werden wie in
llama.cpp vor dem Rendern geparst (die Vorlage iteriert über `arguments|items`); Rolle "developer" -> "system".
parse(): Modell-Ausgabe (ab dem Generierungs-Prompt "<think>\\n") -> reasoning_content, content, tool_calls.
Parameterwerte im Qwen-XML-Format sind roh; Typ aus dem Tool-Schema: string bleibt Text, sonst JSON (Fallback Text).
"""

from __future__ import annotations

import hashlib
import json
import re
from urllib.parse import unquote
import uuid
from pathlib import Path


HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "templates" / "Qwen3.5-4B.jinja"
EOT = "<|im_end|>"


def _raise(msg):
    import jinja2

    raise jinja2.exceptions.TemplateError(msg)


def _env():
    import jinja2
    import jinja2.ext

    class _GenerationExt(jinja2.ext.Extension):
        """No-op Jinja2 extension for HuggingFace {% generation %}...{% endgeneration %} blocks (Qwen4 template)."""
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return jinja2.nodes.Scope(body, lineno=lineno)

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=False,
                             extensions=[_GenerationExt])
    # wie transformers/minja: json.dumps mit ", " und ": ", ohne ASCII-Escapes
    env.filters["tojson"] = lambda x, indent=None: json.dumps(x, ensure_ascii=False, indent=indent)
    env.globals["raise_exception"] = _raise
    return env


_TPL: dict = {}


class TemplateText(str):
    """Vorlagen-Text statt Pfad (L45: Chat-Vorlage aus dem GGUF, tokenizer.chat_template)."""


def _template(template):
    if isinstance(template, TemplateText):
        key = "text:" + hashlib.sha256(template.encode("utf-8")).hexdigest()
        if key not in _TPL:
            _TPL[key] = _env().from_string(str(template))
        return _TPL[key]
    path = str(template or TEMPLATE)
    if path not in _TPL:
        _TPL[path] = _env().from_string(Path(path).read_text(encoding="utf-8"))
    return _TPL[path]


def render_jinja(messages: list[dict], tools: list[dict] | None, enable_thinking: bool = True,
                 add_generation_prompt: bool = True, template: str | Path | None = None, **kwargs) -> str:
    """Über die echte Vorlage (jinja2): Referenz für render_py (Qwen3.5), oder mit `template` eine andere Vorlage,
    z. B. die aus der Bonsai-GGUF (L24b, M1). kwargs = weitere chat_template_kwargs (preserve_thinking, ...)."""
    tpl = _template(template)
    msgs = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "developer":     # pi/OpenAI-Rolle für den Systemprompt; llama-server behandelt sie als system
            m["role"] = "system"
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", tc)
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                tcs.append(tc)
            m["tool_calls"] = tcs
        msgs.append(m)
    return tpl.render(messages=msgs, tools=tools or None, add_generation_prompt=add_generation_prompt,
                      enable_thinking=enable_thinking, **kwargs)


def _resolve_ref(ref: str, root: dict | None) -> dict | None:
    """Löst lokale JSON-Pointer (`#/$defs/...`, `#/definitions/...`) gegen das Parameter-Schema auf (kein Netz)."""
    if not isinstance(ref, str) or not isinstance(root, dict) or not ref.startswith("#"):
        return None
    if ref in ("#", "#/"):
        return root
    if not ref.startswith("#/"):
        return None
    cur = root
    for raw_seg in ref[2:].split("/"):
        if "%" in raw_seg:
            raw_seg = unquote(raw_seg)
        seg = raw_seg.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        elif isinstance(cur, list):
            try:
                cur = cur[int(seg)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return cur if isinstance(cur, dict) else None


def _json_type(val) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, str):
        return "string"
    if isinstance(val, dict):
        return "object"
    if isinstance(val, list):
        return "array"
    return "unknown"


def _matches_types(val, allowed: frozenset[str]) -> bool:
    if not allowed:
        return True
    t = _json_type(val)
    return t in allowed or (t == "integer" and "number" in allowed)


def _deref(schema: dict | None, root: dict | None, seen: frozenset[str] = frozenset()) -> tuple[dict | None, frozenset[str]]:
    while isinstance(schema, dict) and isinstance(schema.get("$ref"), str):
        ref = schema["$ref"]
        if ref in seen:
            return None, seen
        target = _resolve_ref(ref, root)
        if target is None:
            return None, seen | {ref}
        seen = seen | {ref}
        schema = target
    return (schema if isinstance(schema, dict) else None), seen


def _schema_types(schema: dict | None, root: dict | None = None,
                  seen: frozenset[str] = frozenset()) -> frozenset[str]:
    """Ermittelt erlaubte JSON-Schema-Typen (inkl. $ref, anyOf/oneOf/allOf, properties/items, const/enum)."""
    if not isinstance(schema, dict):
        return frozenset()
    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref in seen:
            return frozenset()
        target = _resolve_ref(ref, root)
        return _schema_types(target, root, seen | {ref}) if target is not None else frozenset()
    out: set[str] = set()
    t = schema.get("type")
    if isinstance(t, str):
        out.add(t)
    elif isinstance(t, list):
        out.update(x for x in t if isinstance(x, str))
    for k in ("anyOf", "oneOf"):
        branches = schema.get(k)
        if isinstance(branches, list):
            for b in branches:
                out.update(_schema_types(b, root, seen))
    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        parts = [_schema_types(b, root, seen) for b in all_of]
        non_empty = [p for p in parts if p]
        if non_empty:
            inter = frozenset.intersection(*non_empty)
            out.update(inter if inter else frozenset.union(*non_empty))
    if not out:
        if any(k in schema for k in ("properties", "additionalProperties", "patternProperties", "required",
                                     "minProperties", "maxProperties")):
            out.add("object")
        if any(k in schema for k in ("items", "prefixItems", "minItems", "maxItems")):
            out.add("array")
        if "const" in schema:
            ct = _json_type(schema["const"])
            if ct != "unknown":
                out.add(ct)
        elif isinstance(schema.get("enum"), list):
            for item in schema["enum"]:
                et = _json_type(item)
                if et != "unknown":
                    out.add(et)
    return frozenset(out)


def _tool_schemas(tools: list[dict] | None) -> dict[str, dict]:
    """Werkzeugname -> vollständiges Parameter-Schema (inkl. $defs/definitions für $ref-Auflösung)."""
    out: dict[str, dict] = {}
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function", t)
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        params = fn.get("parameters") or fn.get("input_schema") or {}
        out[fn["name"]] = params if isinstance(params, dict) else {}
    return out


def _param_schema(schemas: dict[str, dict], tool_name: str, param_name: str) -> tuple[dict | None, dict | None]:
    root = schemas.get(tool_name)
    if not isinstance(root, dict):
        return None, None
    props = root.get("properties")
    if isinstance(props, dict) and param_name in props:
        ps = props[param_name]
        return (ps if isinstance(ps, dict) else None), root
    ap = root.get("additionalProperties")
    if isinstance(ap, dict):
        return ap, root
    return None, root


def is_strictly_string_param(schemas: dict[str, dict], tool_name: str, param_name: str) -> bool:
    """True nur wenn der Parameter sicher als rohe Zeichenkette bleibt (unbekannt oder rein `string`)."""
    ps, root = _param_schema(schemas, tool_name, param_name)
    if ps is None:
        return True
    return _schema_types(ps, root) == frozenset({"string"})


def _collect_object_branches(schema: dict | None, root: dict | None,
                             seen: frozenset[str] = frozenset()) -> list[dict]:
    """Sammelt Objekt-Teilschemata (löst $ref, allOf, anyOf/oneOf auf)."""
    schema, seen = _deref(schema, root, seen)
    if schema is None:
        return []
    for k in ("anyOf", "oneOf"):
        branches = schema.get(k)
        if isinstance(branches, list):
            res: list[dict] = []
            for b in branches:
                res.extend(_collect_object_branches(b, root, seen))
            return res
    if isinstance(schema.get("allOf"), list):
        merged_props: dict = {}
        ap = None
        for b in schema["allOf"]:
            for ob in _collect_object_branches(b, root, seen):
                if isinstance(ob.get("properties"), dict):
                    merged_props.update(ob["properties"])
                if isinstance(ob.get("additionalProperties"), dict) and ap is None:
                    ap = ob["additionalProperties"]
        if isinstance(schema.get("properties"), dict):
            merged_props.update(schema["properties"])
        if isinstance(schema.get("additionalProperties"), dict):
            ap = schema["additionalProperties"]
        out: dict = {}
        if merged_props:
            out["properties"] = merged_props
        if ap is not None:
            out["additionalProperties"] = ap
        return [out] if out else []
    types = _schema_types(schema, root, seen)
    if not types or "object" in types:
        return [schema]
    return []


def _select_object_branches(val: dict, branches: list[dict], root: dict | None) -> list[dict]:
    """Filtert Union-Zweige anhand von Diskriminatoren (`const`/1-elementiges `enum`, wie Zod discriminatedUnion)."""
    if len(branches) <= 1:
        return branches
    matched: list[dict] = []
    for b in branches:
        props = b.get("properties")
        if not isinstance(props, dict):
            continue
        ok = True
        has_disc = False
        for pk, ps in props.items():
            ps_d, _ = _deref(ps if isinstance(ps, dict) else None, root)
            if not isinstance(ps_d, dict):
                continue
            if "const" in ps_d:
                has_disc = True
                if pk not in val or val[pk] != ps_d["const"]:
                    ok = False
                    break
            elif isinstance(ps_d.get("enum"), list) and len(ps_d["enum"]) == 1:
                has_disc = True
                if pk not in val or val[pk] != ps_d["enum"][0]:
                    ok = False
                    break
        if ok and has_disc:
            matched.append(b)
    return matched if matched else branches


def _collect_array_schemas(schema: dict | None, root: dict | None,
                           seen: frozenset[str] = frozenset()) -> list[dict]:
    schema, seen = _deref(schema, root, seen)
    if schema is None:
        return []
    for k in ("anyOf", "oneOf"):
        branches = schema.get(k)
        if isinstance(branches, list):
            res: list[dict] = []
            for b in branches:
                res.extend(_collect_array_schemas(b, root, seen))
            return res
    if isinstance(schema.get("allOf"), list):
        items = schema.get("items") if isinstance(schema.get("items"), dict) else None
        prefix = schema.get("prefixItems") if isinstance(schema.get("prefixItems"), list) else None
        for b in schema["allOf"]:
            for ab in _collect_array_schemas(b, root, seen):
                if isinstance(ab.get("items"), dict) and items is None:
                    items = ab["items"]
                if isinstance(ab.get("prefixItems"), list) and prefix is None:
                    prefix = ab["prefixItems"]
        out: dict = {}
        if items is not None:
            out["items"] = items
        if prefix is not None:
            out["prefixItems"] = prefix
        return [out] if out else []
    types = _schema_types(schema, root, seen)
    if not types or "array" in types:
        return [schema]
    return []


_MAX_COERCE_DEPTH = 32


def coerce_value(val, schema: dict | None, root: dict | None = None, *,
                 from_xml: bool = False, seen: frozenset[str] = frozenset(), depth: int = 0):
    """Schema-geführte Typ-Koerzierung (inkl. $ref, anyOf/oneOf/allOf, verschachtelte Objekte/Arrays).

    Reine String-Schemata (z. B. `code`, `content`) werden niemals geparst. Nicht-String-Schemata parsen
    JSON-Strings (bei Bedarf inkl. einfach doppelt-kodierter JSON-Strings) und steigen rekursiv in Objekte/Arrays ab.
    `seen` schützt nur die $ref-Auflösungskette eines einzelnen Knotens; an Property-/Item-Grenzen wird es
    zurückgesetzt und stattdessen durch `depth <= _MAX_COERCE_DEPTH` begrenzt (rekursive Baum-Schemata).
    """
    if depth > _MAX_COERCE_DEPTH or not isinstance(schema, dict):
        return val
    schema, seen = _deref(schema, root, seen)
    if schema is None:
        return val
    allowed = _schema_types(schema, root, seen)
    if allowed == frozenset({"string"}):
        return val
    if isinstance(val, str):
        if from_xml:
            if "string" not in allowed:
                try:
                    parsed = json.loads(val)
                except json.JSONDecodeError:
                    return val
                if isinstance(parsed, str) and allowed:
                    try:
                        parsed2 = json.loads(parsed)
                        if _matches_types(parsed2, allowed):
                            parsed = parsed2
                    except json.JSONDecodeError:
                        pass
                val = parsed
            else:
                # Gemischte Union (z. B. anyOf: [string, object] oder type: [string, null]):
                # nur parsen, wenn das Ergebnis kein String ist und zu einem erlaubten Typ passt.
                try:
                    parsed = json.loads(val)
                except json.JSONDecodeError:
                    return val
                if not isinstance(parsed, str) and _matches_types(parsed, allowed):
                    val = parsed
        elif allowed and "string" not in allowed:
            # Wert kam bereits aus JSON (z. B. JSON-Tool-Call oder verschachteltes Feld), wurde aber stringifiziert.
            try:
                parsed = json.loads(val)
            except json.JSONDecodeError:
                return val
            if _matches_types(parsed, allowed):
                val = parsed
            elif isinstance(parsed, str):
                try:
                    parsed2 = json.loads(parsed)
                    if _matches_types(parsed2, allowed):
                        val = parsed2
                except json.JSONDecodeError:
                    pass
    if isinstance(val, dict):
        branches = _select_object_branches(val, _collect_object_branches(schema, root, seen), root)
        if branches:
            out_d = {}
            for k, v in val.items():
                prop_schemas = []
                for b in branches:
                    props = b.get("properties")
                    if isinstance(props, dict) and k in props and isinstance(props[k], dict):
                        prop_schemas.append(props[k])
                    elif isinstance(b.get("additionalProperties"), dict):
                        prop_schemas.append(b["additionalProperties"])
                if len(prop_schemas) == 1:
                    out_d[k] = coerce_value(v, prop_schemas[0], root, from_xml=False, depth=depth + 1)
                elif len(prop_schemas) > 1:
                    # Mehrere mögliche Zweige: nur koerzieren, wenn keiner davon string erlaubt
                    branch_types = [_schema_types(ps, root) for ps in prop_schemas]
                    if all(bt and "string" not in bt for bt in branch_types):
                        merged = {"anyOf": prop_schemas}
                        out_d[k] = coerce_value(v, merged, root, from_xml=False, depth=depth + 1)
                    else:
                        out_d[k] = v
                else:
                    out_d[k] = v
            return out_d
    elif isinstance(val, list):
        arr_schemas = _collect_array_schemas(schema, root, seen)
        if len(arr_schemas) == 1:
            asch = arr_schemas[0]
            items = asch.get("items")
            prefix = asch.get("prefixItems")
            if isinstance(prefix, list):
                out_l = []
                for idx, elem in enumerate(val):
                    esch = prefix[idx] if idx < len(prefix) else (items if isinstance(items, dict) else None)
                    out_l.append(coerce_value(elem, esch, root, from_xml=False, depth=depth + 1) if isinstance(esch, dict) else elem)
                return out_l
            if isinstance(items, dict):
                return [coerce_value(elem, items, root, from_xml=False, depth=depth + 1) for elem in val]
    return val


def coerce_param(val, schemas: dict[str, dict], tool_name: str, param_name: str, *, from_xml: bool = True):
    ps, root = _param_schema(schemas, tool_name, param_name)
    if ps is None:
        return val
    return coerce_value(val, ps, root, from_xml=from_xml)


def coerce_args(args: dict, schemas: dict[str, dict], tool_name: str, *, from_xml: bool = False) -> dict:
    if not isinstance(args, dict):
        return args
    root = schemas.get(tool_name)
    if not isinstance(root, dict):
        return args
    return {k: coerce_param(v, schemas, tool_name, k, from_xml=from_xml) for k, v in args.items()}


def _param_types(tools: list[dict] | None) -> dict:
    """Abwärtskompatible Sicht: 'string' nur bei reinem String-Schema, sonst repräsentativer Nicht-String-Typ."""
    schemas = _tool_schemas(tools)
    out = {}
    for name, root in schemas.items():
        props = root.get("properties") if isinstance(root, dict) else None
        out[name] = {}
        for k, v in (props or {}).items():
            ts = _schema_types(v if isinstance(v, dict) else None, root)
            if ts == frozenset({"string"}):
                out[name][k] = "string"
            elif len(ts) == 1:
                out[name][k] = next(iter(ts))
            else:
                out[name][k] = "json"
    return out


def _required(tools: list[dict] | None) -> dict:
    """Pflichtparameter je Werkzeug (Fehlermeldung an den Client, wenn einer fehlt)."""
    out = {}
    for t in tools or []:
        fn = t.get("function", t)
        params = fn.get("parameters") or fn.get("input_schema") or {}
        out[fn["name"]] = list(params.get("required") or []) if isinstance(params, dict) else []
    return out


# </function> darf fehlen (L33: dann endet der Aufruf an </tool_call>, der letzte Parameter an dessen Ende)
TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\n?(.*?)(?:</function>\s*)?</tool_call>", re.S)
ANY_TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_XML_BODY_RE = re.compile(r"^\s*<function=([^>\n]+)>\n?(.*?)(?:</function>\s*)?\Z", re.S)
# Zeilenumbruch nach <parameter=…> und vor </parameter> wie in der Vorlage, aber optional (L33: das Modell schreibt
# kurze Werte manchmal in eine Zeile, z. B. <parameter=path>a.py</parameter>; vorher fiel der Parameter still weg)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
OPEN_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?\Z", re.S)


def parse_json_tool_body(body: str) -> tuple[str, dict] | None:
    """Parst JSON-Tool-Calls `<tool_call>{\"name\": ..., \"arguments\": ...}</tool_call>` -> (name, args) oder None."""
    s = body.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    raw_args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_args, dict):
        return None
    return name.strip(), raw_args


def params(body: str) -> list[tuple[str, str]]:
    """Parameter eines <function>-Blocks. Fehlt beim letzten Parameter das schließende </parameter> (L33-Gegenprobe:
    das Modell schreibt manchmal gleich </function>), gilt der Rest bis zum Funktionsende als sein Wert."""
    out, end = [], 0
    for m in PARAM_RE.finditer(body):
        out.append((m.group(1).strip(), m.group(2)))
        end = m.end()
    m = OPEN_RE.search(body, end)
    if m and not body[end: m.start()].strip():
        out.append((m.group(1).strip(), m.group(2)))
    return out


def parse(out: str, tools: list[dict] | None, thinking: bool = True) -> dict:
    """-> {"reasoning_content", "content", "tool_calls"} (OpenAI-Form, arguments als JSON-String)."""
    text = out[: -len(EOT)] if out.endswith(EOT) else out
    reasoning = ""
    if thinking or "</think>" in text:
        i, j = text.find("</think>"), text.find("<tool_call>") if tools else -1
        if j >= 0 and (i < 0 or j < i):    # wie der Fork: <tool_call> beendet das Denken auch ohne </think>
            reasoning, text = text[:j], text[j:]
        elif i >= 0:
            reasoning, text = text[:i], text[i + len("</think>"):]
        else:   # Ausgabe endet im Denken (Längenlimit)
            reasoning, text = text, ""
        reasoning = reasoning.removeprefix("<think>").strip("\n")
    schemas = _tool_schemas(tools)
    calls = []
    first = text.find("<tool_call>")
    content = (text if first < 0 else text[:first]).strip("\n")
    for m in ANY_TOOL_RE.finditer(text):
        body = m.group(1)
        xm = _XML_BODY_RE.match(body)
        if xm:
            name = xm.group(1).strip()
            args = {}
            for k, v in params(xm.group(2)):
                args[k] = coerce_param(v, schemas, name, k, from_xml=True)
        else:
            jp = parse_json_tool_body(body)
            if jp is None:
                continue
            name, raw_args = jp
            args = coerce_args(raw_args, schemas, name, from_xml=False)
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return {"reasoning_content": reasoning, "content": content, "tool_calls": calls}


# ---------------------------------------------------------------------------------------------- ohne jinja2
TOOLS_HEAD = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
TOOLS_TAIL = (
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural "
    "language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question "
    "like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")


def _content(c) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for it in c:
            if not isinstance(it, dict) or "text" not in it:
                raise ValueError("only text content is supported")
            out.append(it["text"])
        return "".join(out)
    raise ValueError("Unexpected content type.")


def _arg(v) -> str:
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)          # wie jinja2 `|string` (Python-Darstellung)


def render_py(messages: list[dict], tools: list[dict] | None, enable_thinking: bool = True,
              add_generation_prompt: bool = True) -> str:
    """Dieselbe Ausgabe wie die Vorlage templates/Qwen3.5-4B.jinja (nur Text-Inhalte), ohne jinja2 – für g1.
    Gleichheit mit render() prüft test_jf.py über alle E2-Turns."""
    msgs = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        msgs.append(m)
    if not msgs:
        raise ValueError("No messages provided.")
    o = []
    if tools:
        o.append("<|im_start|>system\n" + TOOLS_HEAD)
        for t in tools:
            o.append("\n" + json.dumps(t, ensure_ascii=False))
        o.append(TOOLS_TAIL)
        if msgs[0].get("role") == "system":
            c = _content(msgs[0].get("content")).strip()
            if c:
                o.append("\n\n" + c)
        o.append("<|im_end|>\n")
    elif msgs[0].get("role") == "system":
        o.append("<|im_start|>system\n" + _content(msgs[0].get("content")).strip() + "<|im_end|>\n")
    last_q = None
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].get("role") == "user":
            c = _content(msgs[i].get("content")).strip()
            if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                last_q = i
                break
    if last_q is None:
        raise ValueError("No user query found in messages.")
    n = len(msgs)
    for i, m in enumerate(msgs):
        role = m.get("role")
        content = _content(m.get("content")).strip()
        if role == "system":
            if i:
                raise ValueError("System message must be at the beginning.")
        elif role == "user":
            o.append("<|im_start|>user\n" + content + "<|im_end|>\n")
        elif role == "assistant":
            rc = m.get("reasoning_content")
            if not isinstance(rc, str):
                rc = ""
                if "</think>" in content:
                    rc = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                    content = content.split("</think>")[-1].lstrip("\n")
            rc = rc.strip()
            if i > last_q:
                o.append("<|im_start|>assistant\n<think>\n" + rc + "\n</think>\n\n" + content)
            else:
                o.append("<|im_start|>assistant\n" + content)
            tcs = m.get("tool_calls")
            if tcs and isinstance(tcs, list):
                for j, tc in enumerate(tcs):
                    fn = tc.get("function", tc)
                    head = "<tool_call>\n<function=" + fn["name"] + ">\n"
                    o.append(("\n\n" + head if content.strip() else head) if j == 0 else "\n" + head)
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args or "{}")
                        except json.JSONDecodeError:
                            args = {}
                    for k, v in (args or {}).items():
                        o.append("<parameter=" + k + ">\n" + _arg(v) + "\n</parameter>\n")
                    o.append("</function>\n</tool_call>")
            o.append("<|im_end|>\n")
        elif role == "tool":
            if i > 0 and msgs[i - 1].get("role") != "tool":
                o.append("<|im_start|>user")
            o.append("\n<tool_response>\n" + content + "\n</tool_response>")
            if i < n - 1 and msgs[i + 1].get("role") != "tool":
                o.append("<|im_end|>\n")
            elif i == n - 1:
                o.append("<|im_end|>\n")
        else:
            raise ValueError("Unexpected message role.")
    if add_generation_prompt:
        o.append("<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if enable_thinking is False else "<think>\n"))
    return "".join(o)


render = render_py


# ---------------------------------------------------------------------------------------------- Bonsai 2 / Qwen3.8
EFFORT = {"xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
                   "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
          "medium": "",
          "low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
                 "without unnecessary elaboration."}
TEMPLATE_BONSAI = HERE / "templates" / "Bonsai-2-27B.gguf.jinja"


def render_bonsai_py(messages: list[dict], tools: list[dict] | None, enable_thinking: bool = True,
                     add_generation_prompt: bool = True, reasoning_effort: str | None = None,
                     preserve_thinking: bool = True) -> str:
    """Dieselbe Ausgabe wie die Vorlage aus der Bonsai-GGUF (templates/Bonsai-2-27B.gguf.jinja, Qwen3.8-Familie),
    ohne jinja2 – für g1. Unterschiede zu Qwen3.5: Denk-Anweisung je reasoning_effort (Standard xhigh) im
    System-Prompt, sobald Denken an ist; frühere Antworten behalten ihr <think> (preserve_thinking, Standard an);
    Parameterwerte: Text roh, alles andere als JSON. Gleichheit mit der Vorlage: test_api.py."""
    msgs = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        msgs.append(m)
    if not msgs:
        raise ValueError("No messages provided.")
    ri = ""
    if enable_thinking is not False:
        eff = reasoning_effort or "xhigh"
        if eff not in EFFORT:
            raise ValueError(f"Unexpected reasoning effort {eff}. Supported types are xhigh (default), medium, and low.")
        ri = EFFORT[eff]
    o = []
    if tools:
        o.append("<|im_start|>system\n" + (ri + "\n\n" if ri else "") + TOOLS_HEAD)
        for t in tools:
            o.append("\n" + json.dumps(t, ensure_ascii=False))
        o.append(TOOLS_TAIL)
        if msgs[0].get("role") == "system":
            c = _content(msgs[0].get("content")).strip()
            if c:
                o.append("\n\n" + c)
        o.append("<|im_end|>\n")
    elif msgs[0].get("role") == "system":
        c = _content(msgs[0].get("content")).strip()
        if c:
            o.append("<|im_start|>system\n" + (ri + "\n\n" if ri else "") + c + "<|im_end|>\n")
        elif ri:
            o.append("<|im_start|>system\n" + ri + "<|im_end|>\n")
    elif ri:
        o.append("<|im_start|>system\n" + ri + "<|im_end|>\n")
    last_q = None
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].get("role") == "user":
            c = _content(msgs[i].get("content")).strip()
            if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                last_q = i
                break
    if last_q is None:
        raise ValueError("No user query found in messages.")
    n = len(msgs)
    for i, m in enumerate(msgs):
        role = m.get("role")
        content = _content(m.get("content")).strip()
        if role == "system":
            if i:
                raise ValueError("System message must be at the beginning.")
        elif role == "user":
            o.append("<|im_start|>user\n" + content + "<|im_end|>\n")
        elif role == "assistant":
            rc = m.get("reasoning_content")
            rc = rc.strip() if isinstance(rc, str) else ""
            if preserve_thinking is not False or i > last_q:
                o.append("<|im_start|>assistant\n<think>\n" + rc + "\n</think>\n\n" + content)
            else:
                o.append("<|im_start|>assistant\n" + content)
            tcs = m.get("tool_calls")
            if tcs and isinstance(tcs, list):
                for j, tc in enumerate(tcs):
                    fn = tc.get("function", tc)
                    head = "<tool_call>\n<function=" + fn["name"] + ">\n"
                    o.append(("\n\n" + head if content.strip() else head) if j == 0 else "\n" + head)
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args != "" else None
                        except json.JSONDecodeError:
                            args = {}
                    for k, v in (args or {}).items():
                        o.append("<parameter=" + k + ">\n" + (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
                                 + "\n</parameter>\n")
                    o.append("</function>\n</tool_call>")
            o.append("<|im_end|>\n")
        elif role == "tool":
            if i > 0 and msgs[i - 1].get("role") != "tool":
                o.append("<|im_start|>user")
            o.append("\n<tool_response>\n" + content + "\n</tool_response>")
            if i < n - 1 and msgs[i + 1].get("role") != "tool":
                o.append("<|im_end|>\n")
            elif i == n - 1:
                o.append("<|im_end|>\n")
        else:
            raise ValueError("Unexpected message role.")
    if add_generation_prompt:
        o.append("<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if enable_thinking is False else "<think>\n"))
    return "".join(o)


RENDER = {"qwen35": render_py, "bonsai": render_bonsai_py}


# ---------------------------------------------------------------------------------------------- L45: Vorlage aus dem GGUF
KNOWN = {"qwen35": TEMPLATE, "bonsai": TEMPLATE_BONSAI}     # eigene Python-Fassungen (render_py, render_bonsai_py)


def template_info(text: str | None) -> dict:
    """Welche Vorlage bringt das Modell mit (tokenizer.chat_template), und was folgt daraus?
      kind          qwen35 | bonsai: textgleich mit einer Vorlage, für die es eine geprüfte Python-Fassung gibt
                    (Startwert für bekannte Modelle, test_jf); gguf: andere Vorlage -> jinja2 mit dem GGUF-Text;
                    none: keine Vorlage im GGUF -> Qwen3.5-Vorlage als Annahme (mit Hinweis)
      tool_format   qwen3-xml (<tool_call><function=…><parameter=…>: Formatgrammatik wie der Fork) | json | None
      default_thinking   Generierungs-Prompt ohne enable_thinking: True (<think>\n) | False (<think></think>) | None
    Keine Ausführung von Code: jinja2 rendert nur Text (sandboxfreie Umgebung wie llama-server --jinja)."""
    if not text:
        return {"kind": "none", "sha": None, "tool_format": "qwen3-xml", "default_thinking": True,
                "note": "no chat template in the GGUF - assuming the Qwen3.5 template"}
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    kind = next((k for k, p in KNOWN.items() if p.exists() and p.read_text(encoding="utf-8") == text), "gguf")
    if "<tool_call>" in text and "<function=" in text and "<parameter=" in text:
        tf = "qwen3-xml"
    elif "<tool_call>" in text and ("\"name\"" in text or "tojson" in text):
        tf = "json"
    else:
        tf = None
    dt = None
    try:
        out = _template(TemplateText(text)).render(messages=[{"role": "user", "content": "x"}], tools=None,
                                                   add_generation_prompt=True)
        tail = out[out.rfind("<|im_start|>assistant"):] if "<|im_start|>assistant" in out else out[-40:]
        dt = False if "</think>" in tail else True if "<think>" in tail else None
    except Exception as e:                        # noqa: BLE001  (jinja2 fehlt oder Vorlage rendert nicht)
        return {"kind": kind, "sha": sha, "tool_format": tf, "default_thinking": None,
                "note": f"template does not render: {type(e).__name__}: {str(e)[:120]}"}
    return {"kind": kind, "sha": sha, "tool_format": tf, "default_thinking": dt, "note": ""}
