#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate single-header STB-style dist/ranset.h from include/ranset.h and src/*.c."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT, "dist", "ranset.h")

SOURCES = [
    ("entropy", os.path.join(ROOT, "src", "entropy.c")),
    ("transform", os.path.join(ROOT, "src", "transform.c")),
    ("container", os.path.join(ROOT, "src", "container.c")),
    ("codec", os.path.join(ROOT, "src", "codec.c")),
    ("seq", os.path.join(ROOT, "src", "seq.c")),
]

SHARED_HELPERS = [
    "put_u16_le",
    "put_u32_le",
    "put_u64_le",
    "get_u16_le",
    "get_u32_le",
    "get_u64_le",
]


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def strip_ranset_include(src: str) -> str:
    src = re.sub(r'^\s*#include\s+"ranset\.h"\s*\n', "", src, flags=re.MULTILINE)
    src = re.sub(r'^\s*#include\s+"rwt_internal\.h"\s*\n', "", src, flags=re.MULTILINE)
    return src


def namespace_helpers(src: str, mod: str) -> str:
    for h in SHARED_HELPERS:
        src = re.sub(rf"\b{h}\b", f"rwt_{mod}_{h}", src)
    return src


def strip_spdx_header(src: str) -> str:
    return re.sub(r"^/\*\s*SPDX-License-Identifier:.*?\*/\s*\n", "", src, count=1)


def main() -> None:
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    header = strip_spdx_header(read_text(os.path.join(ROOT, "include", "ranset.h")))

    parts = [
        "/*\n",
        " * ranset.h — Single-header Ranset Image Codec (.rwt)\n",
        " *\n",
        " * SPDX-License-Identifier: Apache-2.0\n",
        " * Copyright 2026 corrupt952\n",
        " *\n",
        " * Licensed under the Apache License, Version 2.0 (the \"License\");\n",
        " * you may not use this file except in compliance with the License.\n",
        " * You may obtain a copy of the License at\n",
        " *     http://www.apache.org/licenses/LICENSE-2.0\n",
        " *\n",
        " * Usage:\n",
        " *   In ONE C11 translation unit:\n",
        " *     #define RANSET_IMPLEMENTATION\n",
        " *     #include \"ranset.h\"\n",
        " *   Link with: -lm -pthread\n",
        " */\n\n",
        header.rstrip(),
        "\n\n#ifdef RANSET_IMPLEMENTATION\n",
        "#ifndef RANSET_IMPLEMENTATION_INCLUDED\n",
        "#define RANSET_IMPLEMENTATION_INCLUDED\n",
        "#ifndef RANSET_SINGLE_HEADER_BUILD\n",
        "#define RANSET_SINGLE_HEADER_BUILD 1\n",
        "#endif\n\n",
    ]

    internal_hdr = strip_ranset_include(
        strip_spdx_header(read_text(os.path.join(ROOT, "src", "rwt_internal.h")))
    )
    parts.append("/* ==================== src/rwt_internal.h ==================== */\n")
    parts.append(internal_hdr.rstrip() + "\n\n")

    for mod, path in SOURCES:
        body = strip_ranset_include(strip_spdx_header(read_text(path)))
        body = namespace_helpers(body, mod)
        parts.append(f"/* ==================== src/{mod}.c ==================== */\n")
        parts.append(body.rstrip() + "\n\n")

    parts.append("#endif /* RANSET_IMPLEMENTATION_INCLUDED */\n")
    parts.append("#endif /* RANSET_IMPLEMENTATION */\n")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("".join(parts))

    size_kb = os.path.getsize(OUT_PATH) / 1024.0
    print(f"Generated {OUT_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
