#!/usr/bin/env python3
"""Regenerate the pinned primitive dependencies from a trusted Lean installation.

Use Lean 4.37.1 on PATH and the additional bin directories specified below.
Review the diff before updating the trust base.
No proof or definition is exempt from kernel checking because of this manifest.
"""
import argparse
import os
from pathlib import Path
import hashlib
import json
import struct
import subprocess
import tempfile

ROOTS = """propext Classical.choice Quot.sound Eq Quot Quot.mk Quot.lift Quot.ind
Nat Bool String String.ofList Char.ofNat
Nat.add Nat.sub Nat.mul Nat.div Nat.mod Nat.pow Nat.gcd Nat.beq Nat.ble
Nat.land Nat.lor Nat.xor Nat.shiftLeft Nat.shiftRight""".split()


def word(n):
    return struct.pack("<Q", n)


BYTE_ROOTS = ["ByteArray", "ByteArray.size", "ByteArray.getAsNat!", "UInt8.ofNat"]


def read_export(version, roots, tools):
    env = os.environ.copy()
    if tools:
        prefix = tools.resolve().parent
        env.update(PATH=str(tools.resolve()) + os.pathsep + env["PATH"],
                   LEAN_PATH=str(prefix / "lib/lean"), LEAN_SYSROOT=str(prefix))
    if version in ("4.29.1", "4.34.0-rc2", "4.34.1"):
        # These releases shipped no leanexport. Interpret the 3.1 exporter
        # source with the older toolchain and its own Init declarations.
        main = """
open Lean
public def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{module := `Init}] {}
  LeanExport.dumpEnv env (some (args.map String.toName))
"""
        host = Path(subprocess.check_output(["lean", "--print-prefix"], text=True).strip())
        with tempfile.TemporaryDirectory() as tmp:
            driver = Path(tmp) / "Export.lean"
            driver.write_text((host / "src/lean/LeanExport/Basic.lean").read_text() + main)
            data = subprocess.check_output(["lean", "--run", driver, *roots], env=env)
    else:
        data = subprocess.check_output(["leanexport", "Init", "--", *roots], env=env)
    if json.loads(data.split(b"\n", 1)[0])["meta"]["lean"]["version"] != version:
        raise ValueError(f"Expected Lean {version}")
    names, levels, exprs, decls = {0: (b"", "")}, {0: ("zero", None)}, {}, {}
    for line in data.splitlines():
        item = json.loads(line)
        if "meta" in item:
            continue
        elif "in" in item:
            i = item.pop("in")
            kind, x = item.popitem()
            pre, label = names[x["pre"]]
            if kind == "str":
                raw = x["str"].encode()
                part, text = b"s" + word(len(raw)) + raw, x["str"]
            else:
                part, text = b"n" + word(x["i"]), str(x["i"])
            names[i] = (part + pre, (label + "." if label else "") + text)
        elif "il" in item:
            i = item.pop("il")
            levels[i] = item.popitem()
        elif "ie" in item:
            i = item.pop("ie")
            exprs[i] = item.popitem()
        elif "inductive" in item:
            for k, group in item["inductive"].items():
                for d in group:
                    decls[d["name"]] = (k, d)
        else:
            k, d = item.popitem()
            decls[d["name"]] = (k, d)
    return names, levels, exprs, decls


def fingerprint(root, names, levels, exprs, decls):
    """Breadth-first closure, independent of export indices and binder names."""
    queue, seen = [], set()
    buf = bytearray()

    def ref(i):
        buf.extend(names[i][0] + b";")
        if i not in seen:
            seen.add(i)
            queue.append(i)

    def level(i):
        k, v = levels[i]
        buf.append(["zero", "succ", "max", "imax", "param"].index(k))
        if k == "param":
            buf.extend(word(params.index(v)))
        elif k == "succ":
            level(v)
        elif k != "zero":
            for child in v:
                level(child)

    def expr(i):
        k, v = exprs[i]
        buf.append(["bvar", "-", "sort", "const", "app", "lam", "forallE",
                    "letE", "natVal", "-", "-", "proj"].index(k))
        if k == "bvar" or k == "natVal":
            buf.extend(word(int(v)))
        elif k == "sort":
            level(v)
        elif k == "const":
            ref(v["name"])
            buf.extend(word(len(v["us"])))
            for u in v["us"]:
                level(u)
        elif k == "proj":
            ref(v["typeName"])
            buf.extend(word(v["idx"]))
            expr(v["struct"])
        elif k == "app":
            expr(v["fn"])
            expr(v["arg"])
        else:
            expr(v["type"])
            if k == "letE":
                expr(v["value"])
            expr(v["body"])

    ref(root)
    for i in queue:
        kind, d = decls[i]
        params = d["levelParams"]
        buf.append(["axiom", "def", "opaque", "thm", "quot", "types", "ctors", "recs"].index(kind))
        buf.extend(word(len(params)))
        expr(d["type"])
        if kind == "def":
            expr(d["value"])
        elif kind == "quot":
            buf.append(["type", "ctor", "lift", "ind"].index(d["kind"]))
        elif kind == "types":
            buf.extend(word(d["numParams"]) + word(d["numIndices"]) + word(len(d["ctors"])))
            for ctor in d["ctors"]:
                ref(ctor)
    return hashlib.sha256(buf).hexdigest()


def digests(version, roots, tools=None):
    export = read_export(version, roots, tools)
    ids = {name: i for i, (_, name) in export[0].items()}
    return {name: fingerprint(ids[name], *export) for name in roots}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean438", type=Path, required=True, help="Lean 4.38.0-rc1 bin directory")
    parser.add_argument("--lean429", type=Path, required=True, help="Lean 4.29.1 bin directory")
    parser.add_argument("--lean434rc2", type=Path, required=True, help="Lean 4.34.0-rc2 bin directory")
    parser.add_argument("--lean434", type=Path, required=True, help="Lean 4.34.1 bin directory")
    parser.add_argument("--lean436", type=Path, required=True, help="Lean 4.36.0 bin directory")
    args = parser.parse_args()
    legacy = [
        ("4.29.1", args.lean429),
        ("4.34.0-rc2", args.lean434rc2),
        ("4.34.1", args.lean434),
        ("4.36.0", args.lean436),
    ]
    old = digests("4.37.1", ROOTS)
    new = digests("4.38.0-rc1", ROOTS + BYTE_ROOTS, args.lean438)
    groups = {}
    for version, tools in legacy:
        manifest = digests(version, ROOTS, tools)
        delta = tuple((k, v) for k, v in manifest.items() if old[k] != v)
        if delta:
            groups.setdefault(delta, []).append(version)
    print("namespace leaner\n")
    print("// Generated by scripts/primitive_manifest.py from trusted Lean Init exports.")
    print("pub fn primitive_digest(name: str, format: str, version: str) -> str {")
    for delta, versions in groups.items():
        guard = " || ".join(f'version == "{version}"' for version in versions)
        if len(versions) > 1:
            guard = f"({guard})"
        print('    if format == "3.1.0" && ' + guard + ' {')
        for name, digest in delta:
            print(f'        if name == "{name}" {{ return "{digest}" }}')
        print("    }")
    print('    if format == "3.2.0" {')
    for name, digest in new.items():
        if old.get(name) != digest:
            print(f'        if name == "{name}" {{ return "{digest}" }}')
    print("    }")
    for name, digest in old.items():
        print(f'    if name == "{name}" {{ return "{digest}" }}')
    print('    ""\n}')
