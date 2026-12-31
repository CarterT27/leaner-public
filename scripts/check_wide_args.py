#!/usr/bin/env python3
"""Check that wide_args.py changed nothing but how many bits some parameters have.

    python3 scripts/check_wide_args.py BEFORE.ll AFTER.ll

Both files must have passed LLVM's own verifier: it finds a value of another type than its use says
and a value that is used where it may not have been computed. This finds everything else, without
trusting wide_args.py, with which it shares no code. There is one thing that AFTER may have done.

A parameter `i32 noundef %P` of a function F may have become `i64 noundef %a64.P`. Then

  * F is internal, and all of BEFORE but its metadata has the name of F only where it is defined and
    where it is called directly. So the calls that are looked at here are all there are;
  * each call of F passes, for a constant, the same one from 0 to 2^32 - 1; for a value %V, %arg.N with
    `%arg.N = zext i32 %V to i64` right before the call; or %a64.Q where BEFORE passes a parameter %Q
    that has 64 bits now as well;
  * F begins with `%a32.P = trunc nuw i64 %a64.P to i32`, and has %a32.P wherever BEFORE uses %P;
  * F has no `%Z = zext i32 %P to i64` any more, and %a64.P wherever BEFORE uses %Z.

As then not all parameters have numbers, the first block gets the name %a.entry for its number.

Why this is enough: whoever calls F, %a64.P is the %P of BEFORE with 32 zeros in front of it. So nothing
is lost by the `trunc`, as its `nuw` says, and the `zext` gave the same. `noundef` makes a call that
passes something undefined an error of BEFORE already, so no value here is read twice in two ways. That a
call no longer says in which range the argument is only takes knowledge away.

What remains must be BEFORE to the letter, line by line. Anything unexpected is an error. This may refuse
a right change, but not pass a wrong one.
"""
import re

from _ir_check_common import Refused, compare_files, need, refuse  # noqa: F401  (Refused is for callers)

TOKEN = re.compile(r'"[^"]*"|%[A-Za-z0-9$_.-]+')
SYMBOL = re.compile(r'"[^"]*"|@[A-Za-z0-9$_.-]+')
VALUE = re.compile(r"  (%[A-Za-z0-9$_.-]+) = (.*)")
DIRECT = re.compile(r'(?:  |  %[A-Za-z0-9$_.-]+ = )(?:tail |notail )?call ([^@"]*)(@[A-Za-z0-9$_.-]+)\(')
OURS = ("%a64.", "%a32.", "%arg.", "%a.entry")


def split_module(text):
    """The lines that are in no function, with None for each function, and the lines of the functions."""
    outside, functions, body = [], [], None
    for line in text.split("\n"):
        if line.startswith("define "):
            need(body is None, "a function within a function", line)
            body = []
            outside.append(None)
            functions.append(body)
        if body is None:
            outside.append(line)
        else:
            body.append(line)
            if line == "}":
                body = None
    need(body is None, "a function without an end")
    return outside, functions


def renamed(line, names):
    # Text in quotes is no use of a value.
    return TOKEN.sub(lambda m: names.get(m[0], m[0]), line)


def with_list(line, symbol):
    """`line` as what is before the list in parentheses that follows the symbol, the parts of that, and the rest."""
    begin = line.index(symbol + "(") + len(symbol) + 1
    parts, open_, part = [], 1, ""
    for i in range(begin, len(line)):
        c = line[i]
        need(c != '"', "text in a list of parameters", line)
        open_ += (c in "([{<") - (c in ")]}>")
        if not open_:
            need(c == ")", "a list of parameters that cannot be read", line)
            return line[:begin], [*parts, part.strip()] if part or parts else [], line[i:]
        if c == "," and open_ == 1:
            parts.append(part.strip())
            part = ""
        else:
            part += c
    refuse("a list of parameters without an end", line)


def symbol_of(head):
    """What a line defines: before that there are no other symbols, only words and attributes."""
    return next((s for s in SYMBOL.findall(head) if s[0] == "@"), None)


def wider_parameters(old, new):
    """Which parameters have 64 bits now, by the symbol of the function, as {place: name}."""
    wide = {}
    for a, b in zip(old, new):
        if a[0] == b[0]:
            continue
        symbol = symbol_of(a[0])
        need(symbol and symbol == symbol_of(b[0]) and a[0].startswith("define internal "), "another function", a[0], b[0])
        need(symbol not in wide, "a function that is there twice", a[0])
        before, params, rest = with_list(a[0], symbol)
        still, others, end = with_list(b[0], symbol)
        need(before == still and rest == end and len(params) == len(others), "a function that is defined in another way", a[0], b[0])
        places = {}
        for i, (p, q) in enumerate(zip(params, others)):
            if p != q:
                m = re.fullmatch(r"i32 noundef %([A-Za-z0-9$_.-]+)", p)
                need(m and q == f"i64 noundef %a64.{m[1]}", "another parameter", p, q)
                places[i] = m[1]
        need(places, "a function that is defined in another way", a[0], b[0])
        numbers = [int(m[1]) for p in params if (m := re.search(r" %([0-9]+)$", p))]
        need(numbers == list(range(len(numbers))), "parameters with other numbers", a[0])
        wide[symbol] = places, f"%{len(numbers)}"
    return wide


def only_called(text, wide):
    """Every use of these functions must be a direct call."""
    names = {s[1:] for s in wide}
    for line in text.split("\n"):
        if line.startswith("!"):
            continue
        found = [s for s in SYMBOL.findall(line) if s in wide]
        for quoted in re.findall(r'@"([^"]*)"', line):
            need(quoted not in names, "a quoted reference to a widened function", line)
        # Assembly (inline or module-level) could name one, too; decode LLVM \XX escapes first.
        if re.search(r"\basm\b", line):
            for quoted in re.findall(r'"([^"]*)"', line):
                decoded = re.sub(r"\\([0-9A-Fa-f]{2})", lambda m: chr(int(m[1], 16)), quoted)
                need(names.isdisjoint(re.findall(r"[A-Za-z0-9_.]+", decoded)), "assembly that names a function", line)
        if not found:
            continue
        need(len(found) == 1, "a function that is used for more than a call", line)
        if line.startswith("define "):
            need(symbol_of(line) == found[0], "a function that is used for more than a call", line)
        else:
            m = DIRECT.match(line)
            need(m and m[2] == found[0], "a function that is used for more than a call", line)


def check_call(line, new, at, places, callee, own):
    """Compares a call, whose names are the new ones already, with what is at new[at]. Gives the place behind."""
    extended = {}
    while m := re.fullmatch(r"  (%arg\.[0-9]+) = zext i32 (%[A-Za-z0-9$_.-]+) to i64", new[at]):
        need(m[1] not in extended, "an extension made twice", new[at])
        extended[m[1]] = m[2]
        at += 1
    need(callee + "(" in new[at], "another call", line, new[at])
    before, args, rest = with_list(line, callee)
    still, others, end = with_list(new[at], callee)
    need(before == still and rest == end and len(args) == len(others) > max(places), "another call", line, new[at])
    used = set()
    for i, (a, b) in enumerate(zip(args, others)):
        if i not in places:
            need(a == b, "another argument", line, new[at])
            continue
        m = re.fullmatch(r"i32 noundef (?:range\(i32 -?[0-9]+, -?[0-9]+\) )?(\S+)", a)
        w = re.fullmatch(r"i64 noundef (\S+)", b)
        need(m and w, "an argument that cannot be read", line, new[at])
        if re.fullmatch(r"-?[0-9]+", m[1]):
            need(-2**31 <= int(m[1]) < 2**32 and w[1] == str(int(m[1]) % 2**32), "another constant", line, new[at])
        elif w[1].startswith("%a64."):
            need(w[1][5:] in own and m[1] == "%a32." + w[1][5:], "another parameter passed on", line, new[at])
        else:
            need(extended.get(w[1]) == m[1] and w[1] not in used, "an argument that is not what it was", line, new[at])
            used.add(w[1])
    need(used == extended.keys(), "an extension of something else", new[at])
    return at + 1, extended.keys()


def check_function(old, new, wide):
    values, names, own, at, made = {}, {}, (), 1, set()
    for line in old:
        if m := VALUE.fullmatch(line):
            need(m[1] not in values, "a value that is computed twice", line)
            values[m[1]] = m[2]
    new = [*new, ""]  # so that there always is a next line; it is equal to none of BEFORE's
    if old[0] != new[0]:
        places, first = wide[symbol_of(old[0])]
        own = set(places.values())
        need(len(old) > 1 and old[1].startswith("  "), "a first block with a name", old[0])
        need(new[at] == "a.entry:", "a first block without a name", new[at])
        for name in places.values():
            at += 1
            need(new[at] == f"  %a32.{name} = trunc nuw i64 %a64.{name} to i32", "a low half that is not one", new[at])
        at += 1
        names = {first: "%a.entry", **{"%" + n: "%a32." + n for n in own}}
        for value, text in values.items():
            m = re.fullmatch(r"zext (?:nneg )?i32 %([A-Za-z0-9$_.-]+) to i64", text)
            if m and m[1] in own:
                names[value] = "%a64." + m[1]
    for line in old[1:]:
        m = VALUE.fullmatch(line)
        if m and names.get(m[1], "").startswith("%a64."):
            continue
        now = renamed(line, names)
        if (c := DIRECT.match(line)) and c[2] in wide:
            at, more = check_call(now, new, at, wide[c[2]][0], c[2], own)
            need(made.isdisjoint(more), "an extension made twice", now)
            made |= more
            continue
        need(now == new[at], "a line that is different", now, new[at])
        at += 1
    need(at == len(new) - 1, "lines that are new", new[at])


def check(before, after):
    """Raises Refused, or returns how many functions and parameters have more bits."""
    need(not any(name in before for name in OURS) and "a.entry" not in before, "the module already has names like the new ones")
    (around, old), (still, new) = split_module(before), split_module(after)
    need(around == still and len(old) == len(new), "a change outside of functions")
    wide = wider_parameters(old, new)
    only_called(before, wide)
    for a, b in zip(old, new):
        check_function(a, b, wide)
    return len(wide), sum(len(places) for places, _ in wide.values())


def main():
    compare_files(check, "{1} parameters of {0} functions have 64 bits, all else as before")


if __name__ == "__main__":
    main()
