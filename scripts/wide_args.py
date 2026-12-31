"""Pass ids with 64 bits, in LLVM IR that is already optimised.

An id has 32 bits, and an address needs it with 64. A caller nearly always has the 64 bits: whatever
writes a 32-bit register clears the rest of it. But the convention for calls does not promise that, so
a function that gets an i32 extends it again with an instruction, in each block that has an address of
it. Here an internal function gets an i64 for each parameter that is an i32. Its calls extend what they
pass, and `trunc nuw` tells LLVM in the function that the upper half is clear.

A wrong choice costs time and nothing else: check_wide_args.py, which build_optimized.py runs on the
result, accepts only calls and functions that agree.
"""
import re

NAME = re.compile(r'"[^"]*"|%[\w.$-]+')
FUNCTION = re.compile(r"^define [^\n]*\n.*?^\}$", re.DOTALL | re.MULTILINE)
INTERNAL = re.compile(r"define internal [^@\n]*(@[\w.$-]+)\(")
CALL = re.compile(r"  (?:%[\w.$-]+ = )?(?:tail |notail )?call [^@\n\"]*(@[\w.$-]+)\(")
ID = re.compile(r"i32 noundef (%[\w.$-]+)")


def in_parentheses(line, start):
    """The parts between commas from `start` to the parenthesis that ends the list, and where that is."""
    parts, depth, at, i = [], 0, start, start
    while depth or line[i] != ")":
        depth += (line[i] in "([{<") - (line[i] in ")]}>")
        if line[i] == "," and not depth:
            parts.append(line[at:i].strip())
            at = i + 1
        i += 1
    return [*parts, line[at:i].strip()] if i > start else [], i


def wide_args(text):
    """`text` with ids of 64 bits in calls, and the number of parameters that have them."""
    # A function that is used for anything but direct calls stays as it is.
    mentions, calls, wide = {}, {}, {}
    for line in text.split("\n"):
        if not line.startswith("!"):
            for name in re.findall(r"@[\w.$-]+", re.sub(r'"[^"]*"', "", line)):
                mentions[name] = mentions.get(name, 0) + 1
            if m := CALL.match(line):
                calls[m[1]] = calls.get(m[1], 0) + 1
    for found in FUNCTION.finditer(text):
        head = found[0].split("\n", 1)[0]
        if (m := INTERNAL.match(head)) and mentions[m[1]] == calls.get(m[1], 0) + 1:
            params, _ = in_parentheses(head, m.end())
            if ids := {i for i, p in enumerate(params) if ID.fullmatch(p)}:
                wide[m[1]] = ids
    count = 0

    def one(found):
        nonlocal count
        lines = found[0].split("\n")
        own, first = {}, []
        if (m := INTERNAL.match(lines[0])) and m[1] in wide:
            params, end = in_parentheses(lines[0], m.end())
            # The first block has the next number, but only as long as all parameters have one.
            block = "%" + str(sum(bool(re.search(r"%\d+$", p)) for p in params))
            for i in sorted(wide[m[1]]):
                name = params[i].split()[-1][1:]
                own["%" + name] = "%a32." + name
                params[i] = f"i64 noundef %a64.{name}"
                first.append(f"  %a32.{name} = trunc nuw i64 %a64.{name} to i32")
            lines[0] = lines[0][:m.end()] + ", ".join(params) + lines[0][end:]
            new, body = {**own, block: "%a.entry"}, []
            for line in lines[1:]:
                z = re.fullmatch(r"  (%\S+) = zext (?:nneg )?i32 (%\S+) to i64", line)
                if z and z[2] in own:
                    new[z[1]] = "%a64." + z[2][1:]
                else:
                    body.append(line)
            lines = [lines[0], "a.entry:", *first, *(NAME.sub(lambda m: new.get(m[0], m[0]), line) for line in body)]
        out, extended = [], 0
        for line in lines:
            m = CALL.match(line)
            if m and m[1] in wide:
                args, end = in_parentheses(line, m.end())
                for i in wide[m[1]]:
                    # What the caller says of the range is about 32 bits.
                    kind, value = re.sub(r"range\(i32 [^)]*\) ", "", args[i]).rsplit(" ", 1)
                    if value.startswith("%a32."):
                        value = "%a64." + value[5:]
                    elif value.startswith("%"):
                        extended += 1
                        out.append(f"  %arg.{extended} = zext i32 {value} to i64")
                        value = f"%arg.{extended}"
                    else:
                        value = str(int(value) % 2**32)
                    args[i] = f"{kind.replace('i32', 'i64', 1)} {value}"
                line = line[:m.end()] + ", ".join(args) + line[end:]
            out.append(line)
        count += len(first)
        return "\n".join(out)
    return FUNCTION.sub(one, text), count
