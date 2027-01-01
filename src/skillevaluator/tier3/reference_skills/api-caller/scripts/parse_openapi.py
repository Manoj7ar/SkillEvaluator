#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Parse an OpenAPI spec and return available operations with their parameters.
Helps the LLM understand what endpoints are available and how to call them.
"""

import json
import sys
import urllib.error
import urllib.request
from urllib.parse import unquote

from url_safety import join_url_path, resolve_openapi_server_url, validate_http_url


def fetch_spec(url: str) -> tuple[dict, str]:
    """Fetch OpenAPI spec from URL. Returns the spec and its final URL after redirects."""
    try:
        req = urllib.request.Request(validate_http_url(url), headers={"User-Agent": "api-caller/1.0"})
        # validate_http_url() rejects non-HTTP schemes before this request.
        with urllib.request.urlopen(req, timeout=30) as response:  # nosec B310
            content = response.read().decode("utf-8-sig")
            return json.loads(content), getattr(response, "url", None) or url
    except Exception as e:
        return {"error": f"Failed to fetch spec: {e!s}"}, url


def _resolve_parameter(spec: dict, parameter: dict) -> dict:
    """Follow a reference into the same document, such as ``#/components/parameters/Limit``.

    A reference to another document, or one that does not lead to an object, is returned as it is.
    """
    for _ in range(8):  # a reference can point at another one; stop on a loop
        ref = parameter.get("$ref")
        if not isinstance(ref, str) or not ref.startswith("#/"):
            break
        target = spec
        for token in unquote(ref[2:]).split("/"):
            target = target.get(token.replace("~1", "/").replace("~0", "~")) if isinstance(target, dict) else None
        if not isinstance(target, dict):
            break
        parameter = target
    return parameter


def _resolved_parameters(spec: dict, container: object) -> list[dict]:
    if not isinstance(container, list):
        return []
    return [_resolve_parameter(spec, parameter) for parameter in container if isinstance(parameter, dict)]


def _identity(parameter: dict) -> tuple[str, str] | None:
    name, location = parameter.get("name"), parameter.get("in")
    return (name, location) if isinstance(name, str) and isinstance(location, str) else None


def parse_parameters(params: list) -> list:
    """Parse parameter definitions."""
    result = []
    for p in params:
        if not isinstance(p, dict):
            continue
        schema = p.get("schema")
        if schema is None:
            schema = {}
        description = p.get("description")
        param_info = {
            "name": p.get("name"),
            "in": p.get("in"),  # path, query, header, cookie
            "required": p.get("required", False),
        }
        if isinstance(schema, bool):
            param_info["schema"] = schema
        elif isinstance(schema, dict):
            # OpenAPI 3 puts type under schema; Swagger 2.0 puts it on the parameter.
            schema_type = schema.get("type")
            if schema_type is None:
                schema_type = p.get("type") or "string"
            param_info["type"] = schema_type
        else:
            param_info["type"] = "string"
        param_info["description"] = description[:100] if isinstance(description, str) else ""
        result.append(param_info)
    return result


def parse_request_body(body: dict) -> dict:
    """Parse request body schema."""
    if not body or not isinstance(body, dict):
        return None

    content = body.get("content")
    media = content.get("application/json") if isinstance(content, dict) else None
    json_content = media if isinstance(media, dict) else {}
    schema = json_content.get("schema", {})
    if isinstance(schema, bool):
        return {"schema": schema}
    if not isinstance(schema, dict):
        schema = {}

    # Extract properties if it's an object
    properties = schema.get("properties", {})
    required = schema.get("required")
    if not isinstance(required, list):
        required = []

    if properties and isinstance(properties, dict):
        fields = []
        for name, prop in properties.items():
            if isinstance(prop, bool):
                field = {"name": name, "schema": prop}
                prop = {}
            else:
                if not isinstance(prop, dict):
                    prop = {}
                field = {"name": name, "type": prop.get("type", "string")}
            description = prop.get("description")
            field["required"] = name in required
            field["description"] = description[:50] if isinstance(description, str) else ""
            fields.append(field)
        return {"fields": fields}

    return {"type": schema.get("type", "object")}


def parse_spec(spec: dict, filter_path: str | None = None, spec_url: str | None = None) -> dict:
    """Parse OpenAPI spec and extract operations."""
    if not isinstance(spec, dict):
        raise ValueError("OpenAPI spec must be a JSON object")
    info = spec.get("info")
    if not isinstance(info, dict):
        info = {}
    base_url = resolve_openapi_server_url(spec, spec_url)

    paths = spec.get("paths")
    if not isinstance(paths, dict):
        paths = {}
    operations = []

    for path, methods in paths.items():
        # Optional: filter by path substring
        if filter_path and filter_path.lower() not in path.lower():
            continue
        if not isinstance(methods, dict):
            continue

        for method, details in methods.items():
            if method in ["get", "post", "put", "delete", "patch"] and isinstance(details, dict):
                parameters = _resolved_parameters(spec, details.get("parameters"))
                # Path Item parameters apply to every operation; an operation parameter with the
                # same name and location replaces one. An entry without both, such as a reference
                # that cannot be followed, is not inherited and replaces nothing.
                merged = {
                    identity: parameter
                    for parameter in _resolved_parameters(spec, methods.get("parameters"))
                    if (identity := _identity(parameter))
                }
                if merged:
                    for index, parameter in enumerate(parameters):
                        merged[_identity(parameter) or index] = parameter
                    parameters = list(merged.values())

                op = {
                    "method": method.upper(),
                    "path": path,
                }
                try:
                    operation_base_url = resolve_openapi_server_url(
                        spec, spec_url, path_item=methods, operation=details
                    )
                except ValueError as exc:
                    op["error"] = str(exc)
                else:
                    op["full_url"] = join_url_path(operation_base_url, path)
                summary = details.get("summary")
                op.update(
                    {
                        "operation_id": details.get("operationId", ""),
                        "summary": summary[:100] if isinstance(summary, str) else "",
                        "parameters": parse_parameters(parameters),
                    }
                )

                # Parse request body for POST/PUT/PATCH
                if method in ["post", "put", "patch"]:
                    body = parse_request_body(details.get("requestBody"))
                    if body:
                        op["request_body"] = body

                operations.append(op)

    return {
        "api_name": info.get("title", "Unknown API"),
        "version": info.get("version", ""),
        "base_url": base_url,
        "total_operations": len(operations),
        "operations": operations[:20],  # Limit to first 20 to avoid context bloat
    }


def main():
    if len(sys.argv) < 2:
        print(
            json.dumps(
                {
                    "error": "Usage: parse_openapi.py <spec_url> [filter_path]",
                    "example": "parse_openapi.py https://api.weather.gov/openapi.json points",
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    spec_url = sys.argv[1]
    filter_path = sys.argv[2] if len(sys.argv) > 2 else None

    # Fetch the spec
    spec, final_url = fetch_spec(spec_url)
    if isinstance(spec, dict) and "error" in spec:
        print(json.dumps(spec, indent=2), file=sys.stderr)
        sys.exit(1)

    # Parse and return operations
    try:
        result = parse_spec(spec, filter_path, spec_url=final_url)
    except ValueError as exc:
        print(json.dumps({"error": f"Invalid input: {exc}"}, indent=2), file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
