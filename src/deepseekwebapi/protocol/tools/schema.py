"""JSON Schema validation for parsed tool arguments."""

from __future__ import annotations

import re
import urllib.parse
from typing import Any

from .context import ToolContext
from .jsonish import LooseJsonParser


class SchemaError(Exception):
    """Internal exception raised when a schema definition is malformed."""


class JsonSchemaValidator:
    """Subset JSON Schema validator supporting $ref, combinators, and type constraints."""

    _NAMED_GROUP_RE = re.compile(r"\(\?<(?=[A-Za-z_])")

    def __init__(self, root: Any) -> None:
        self.root = root

    @classmethod
    def json_equal(cls, a: Any, b: Any) -> bool:
        """Compare two JSON values according to JSON equality rules."""
        if isinstance(a, bool) or isinstance(b, bool):
            return isinstance(a, bool) and isinstance(b, bool) and a == b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a == b
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(cls.json_equal(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(cls.json_equal(x, y) for x, y in zip(a, b, strict=True))
        return type(a) is type(b) and a == b

    @staticmethod
    def type_matches(type_name: Any, value: Any) -> bool:
        """Check whether value satisfies a JSON Schema primitive type name."""
        if type_name == "null":
            return value is None
        if type_name == "boolean":
            return isinstance(value, bool)
        if type_name == "object":
            return isinstance(value, dict)
        if type_name == "array":
            return isinstance(value, list)
        if type_name == "string":
            return isinstance(value, str)
        if type_name == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if type_name == "integer":
            if isinstance(value, bool):
                return False
            return isinstance(value, int) or (isinstance(value, float) and value.is_integer())
        raise SchemaError(f"unknown type {type_name!r}")

    @classmethod
    def js_pattern(cls, pattern: str) -> re.Pattern[str] | None:
        """Compile a regex pattern, converting JS named groups to Python syntax."""
        try:
            return re.compile(cls._NAMED_GROUP_RE.sub("(?P<", pattern))
        except re.error, TypeError:
            return None

    def _resolve(self, ref: str) -> Any:
        if ref == "#":
            return self.root
        if not ref.startswith("#/"):
            return True
        node: Any = self.root
        for part in ref[2:].split("/"):
            part = urllib.parse.unquote(part).replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            else:
                raise SchemaError(f"unresolvable $ref {ref}")
        return node

    def valid(self, schema: Any, value: Any, depth: int = 0) -> bool:
        """Return True if value conforms to schema."""
        if depth > 48:
            raise SchemaError("schema nesting too deep")
        if schema is True:
            return True
        if schema is False:
            return False
        if not isinstance(schema, dict):
            raise SchemaError("schema must be an object or boolean")
        if isinstance(schema.get("$ref"), str) and not self.valid(
            self._resolve(schema["$ref"]), value, depth + 1
        ):
            return False
        if "type" in schema:
            types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
            if not any(self.type_matches(t, value) for t in types) and not (
                schema.get("nullable") is True and value is None
            ):
                return False
        if (
            "enum" in schema
            and isinstance(schema["enum"], list)
            and not any(self.json_equal(value, option) for option in schema["enum"])
        ):
            return False
        if "const" in schema and not self.json_equal(value, schema["const"]):
            return False
        if isinstance(value, dict) and not self._object_ok(schema, value, depth):
            return False
        if isinstance(value, list) and not self._array_ok(schema, value, depth):
            return False
        if isinstance(value, str) and not self._string_ok(schema, value):
            return False
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and not self._number_ok(schema, value)
        ):
            return False
        return self._combinators_ok(schema, value, depth)

    def _combinators_ok(self, schema: dict[str, Any], value: Any, depth: int) -> bool:
        for sub in schema.get("allOf") or [] if isinstance(schema.get("allOf"), list) else []:
            if not self.valid(sub, value, depth + 1):
                return False
        if isinstance(schema.get("anyOf"), list) and not any(
            self.valid(s, value, depth + 1) for s in schema["anyOf"]
        ):
            return False
        if (
            isinstance(schema.get("oneOf"), list)
            and sum(1 for s in schema["oneOf"] if self.valid(s, value, depth + 1)) != 1
        ):
            return False
        if "not" in schema and self.valid(schema["not"], value, depth + 1):
            return False
        if "if" in schema:
            branch = "then" if self.valid(schema["if"], value, depth + 1) else "else"
            if branch in schema and not self.valid(schema[branch], value, depth + 1):
                return False
        return True

    def _object_ok(self, schema: dict[str, Any], value: dict[str, Any], depth: int) -> bool:
        raw_props = schema.get("properties")
        props: dict[str, Any] = raw_props if isinstance(raw_props, dict) else {}
        raw_patterns = schema.get("patternProperties")
        patterns: dict[str, Any] = raw_patterns if isinstance(raw_patterns, dict) else {}
        required = schema.get("required")
        if isinstance(required, list) and any(
            isinstance(k, str) and k not in value for k in required
        ):
            return False
        if isinstance(schema.get("minProperties"), int) and len(value) < schema["minProperties"]:
            return False
        if isinstance(schema.get("maxProperties"), int) and len(value) > schema["maxProperties"]:
            return False
        compiled = [(p, self.js_pattern(p), s) for p, s in patterns.items()]
        for key, item in value.items():
            matched = False
            if key in props:
                matched = True
                if not self.valid(props[key], item, depth + 1):
                    return False
            for _, regex, sub in compiled:
                if regex is not None and regex.search(key):
                    matched = True
                    if not self.valid(sub, item, depth + 1):
                        return False
            if (
                not matched
                and "additionalProperties" in schema
                and not self.valid(schema["additionalProperties"], item, depth + 1)
            ):
                return False
            if "propertyNames" in schema and not self.valid(
                schema["propertyNames"], key, depth + 1
            ):
                return False
        for key, needed in (
            (schema.get("dependentRequired") or {}).items()
            if isinstance(schema.get("dependentRequired"), dict)
            else []
        ):
            if key in value and isinstance(needed, list) and any(n not in value for n in needed):
                return False
        for key, sub in (
            (schema.get("dependentSchemas") or {}).items()
            if isinstance(schema.get("dependentSchemas"), dict)
            else []
        ):
            if key in value and not self.valid(sub, value, depth + 1):
                return False
        return True

    def _array_ok(self, schema: dict[str, Any], value: list[Any], depth: int) -> bool:
        missing = LooseJsonParser.MISSING
        prefix = schema.get("prefixItems")
        items = schema.get("items", missing)
        if isinstance(items, list):
            prefix, items = items, schema.get("additionalItems", missing)
        prefix = prefix if isinstance(prefix, list) else []
        for index, item in enumerate(value):
            if index < len(prefix):
                if not self.valid(prefix[index], item, depth + 1):
                    return False
            elif items is not missing and not self.valid(items, item, depth + 1):
                return False
        if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
            return False
        if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
            return False
        if schema.get("uniqueItems") is True:
            for i in range(len(value)):
                if any(self.json_equal(value[i], value[j]) for j in range(i + 1, len(value))):
                    return False
        if "contains" in schema:
            hits = sum(1 for item in value if self.valid(schema["contains"], item, depth + 1))
            low = schema.get("minContains", 1) if isinstance(schema.get("minContains"), int) else 1
            if hits < low:
                return False
            if isinstance(schema.get("maxContains"), int) and hits > schema["maxContains"]:
                return False
        return True

    @classmethod
    def _string_ok(cls, schema: dict[str, Any], value: str) -> bool:
        if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
            return False
        if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
            return False
        if isinstance(schema.get("pattern"), str):
            regex = cls.js_pattern(schema["pattern"])
            if regex is not None and not regex.search(value):
                return False
        return True

    @staticmethod
    def _number_ok(schema: dict[str, Any], value: float) -> bool:
        def num(key: str) -> float | None:
            v = schema.get(key)
            return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

        minimum = num("minimum")
        maximum = num("maximum")
        exclusive_minimum = num("exclusiveMinimum")
        exclusive_maximum = num("exclusiveMaximum")
        if minimum is not None:
            if schema.get("exclusiveMinimum") is True and value <= minimum:
                return False
            if value < minimum:
                return False
        if maximum is not None:
            if schema.get("exclusiveMaximum") is True and value >= maximum:
                return False
            if value > maximum:
                return False
        if exclusive_minimum is not None and value <= exclusive_minimum:
            return False
        if exclusive_maximum is not None and value >= exclusive_maximum:
            return False
        step = num("multipleOf")
        if step:
            quotient = value / step
            if abs(quotient - round(quotient)) > 1e-9:
                return False
        return True

    @classmethod
    def is_valid(cls, schema: Any, value: Any) -> bool:
        """Validate value against schema, returning False on schema or recursion errors."""
        try:
            return cls(schema).valid(schema, value)
        except SchemaError, RecursionError, TypeError:
            return False

    @classmethod
    def validate_tool_arguments(cls, tools: object, name: str, args: dict[str, Any]) -> bool:
        """Validate parsed tool arguments against the matching tool parameter schema."""
        definition = ToolContext.find_tool_definition(tools, name)
        if definition is None:
            return False
        fn = definition["function"]
        schema = fn.get("parameters", LooseJsonParser.MISSING)
        if schema is LooseJsonParser.MISSING:
            return True
        if not isinstance(schema, (dict, bool)):
            return False
        return cls.is_valid(schema, args)


json_schema_valid = JsonSchemaValidator.is_valid
validate_tool_arguments = JsonSchemaValidator.validate_tool_arguments
