"""For build_optimized.py: have the addresses of the big tables in the instructions.

In the functions for one thread, scripts/one_place.c keeps six tables of an Hc at places that are
known. Each load of where one of these is, from the Vec in the_hc, is replaced:

- four tables are below 2 GiB, where an instruction can have the address itself;
- the nodes and `many` are at a fixed distance from the base of the segment gs, which LLVM knows as
  the address space 256. Only loads, stores and copies can go there. The small functions in PASSED,
  which are inlined, get a copy whose first parameter is such an address. Any other use of a pointer,
  such as to pass it on, stays as it is and gets the same address from the Vec.

check_fixed_tables.py makes sure that this is all that was done.
"""
import re

GS = "ptr addrspace(256)"
COPY = "@llvm.memcpy.p0.p0.i64"
PASSED = ("same_wide", "put_wide")


def never(body):
    """Blocks that only a condition of use_one_place leads to that is always false."""
    no = re.findall(r"^  (%\d+) = icmp ne i64 0, 0$", body, re.MULTILINE)
    found = set()
    for c, yes in re.findall(r"^  br i1 (%\d+), label (%\d+), label %\d+", body, re.MULTILINE):
        if c in no and len(re.findall(rf"label {yes}(?!\d)", body)) == 1:
            found.add(yes)
    # And what only follows one of those.
    blocks = dict(zip((f"%{n}" for n in re.findall(r"^(\d+):", body, re.MULTILINE)),
                      re.split(r"^\d+:.*\n", body, flags=re.MULTILINE)[1:]))
    todo = list(found)
    while todo:
        for target in re.findall(r"label (%\d+)", blocks[todo.pop()]):
            if target not in found and len(re.findall(rf"label {target}(?!\d)", body)) == 1:
                found.add(target)
                todo.append(target)
    return found


def fix_tables(text, low, segment):
    """low and segment: symbol -> where the Vec is in an Hc. Returns the text and how many loads of
    each table's place are left out."""
    counts = dict.fromkeys([*low, *segment], 0)
    kinds, called = set(), set()

    def one(m, parameter=None):
        lines, fields, bases, twins = m[0].split("\n"), {}, {}, {}
        if parameter:
            twins[parameter] = parameter
        places = {at: name for name, at in [*low.items(), *segment.items()]}
        # Where paths meet, all of them may have loaded the same.
        loads = {}
        if not parameter:
            at = {v: places[int(n)] for v, n in re.findall(
                r"^  (%[\w.]+) = getelementptr inbounds(?: nuw)? i8, ptr @the_hc, i64 (\d+)$", m[0], re.MULTILINE) if int(n) in places}
            loads = {v: at[a] for v, a in re.findall(r"^  (%[\w.]+) = load ptr, ptr (%[\w.]+), align 8", m[0], re.MULTILINE) if a in at}
        dead = never(m[0]) if loads else ()
        meet = {v: {x for x, block in re.findall(r"\[ ([^,]+), (%[\w.]+) \]", all_of) if block not in dead} for v, all_of in
                re.findall(r"^  (%[\w.]+) = phi ptr (.*)$", m[0], re.MULTILINE)}
        while more := {v: loads[min(vs)] for v, vs in meet.items() if v not in loads and vs and vs <= loads.keys()
                       and len({loads[x] for x in vs}) == 1}:
            loads.update(more)
        for v in meet.keys() & loads.keys():
            if loads[v] in segment:
                bases[v] = f"@{loads[v]}"
        out = []
        for line in lines:
            if f := re.match(r"  (%[\w.]+) = getelementptr inbounds(?: nuw)? i8, ptr @the_hc, i64 (\d+)$", line):
                if int(f[2]) in places:
                    fields[f[1]] = places[int(f[2])]
            elif (f := re.match(r"  (%[\w.]+) = load ptr, ptr (%[\w.]+), align 8", line)) and f[2] in fields:
                name = fields[f[2]]
                counts[name] += 1
                if name in low:
                    line = f"  {f[1]} = getelementptr i8, ptr @{name}, i64 0"
                else:
                    bases[f[1]] = f"@{name}"
            elif f := re.match(r"  (%[\w.]+) = getelementptr (?:inbounds )?(?:nuw )?(\[\d+ x i8\]|i8), ptr (%[\w.]+), i64 (\S+)$", line):
                base = bases.get(f[3]) or twins.get(f[3])
                if base:
                    twins[f[1]] = f"%gs.{f[1][1:]}"
                    if not parameter:
                        out.append(line)
                    line = f"  {twins[f[1]]} = getelementptr {f[2]}, {GS} {base}, i64 {f[4]}"
            elif f := re.match(r"(  (?:%[\w.]+ = load [^,]+|store .+), )ptr (%[\w.]+)(, align .*)$", line):
                if f[2] in twins:
                    line = f"{f[1]}{GS} {twins[f[2]]}{f[3]}"
            elif f := re.match(rf'(  .*call fastcc [^@]*)(@"[^"]*\.(?:{"|".join(PASSED)})\$\w+)"\(ptr (%[\w.]+), (.*)$', line):
                if f[3] in twins:
                    called.add(f[2] + '"')
                    line = f'{f[1]}{f[2]}.gs"({GS} {twins[f[3]]}, {f[4]}'
            elif COPY + "(" in line:
                f = re.match(rf"(  (?:tail )?call void ){COPY}\(ptr (.*?)([%@][\w.]+), ptr (.*?)([%@][\w.]+)(, i64 .*)$", line)
                spaces, sides = "", []
                for how, pointer in ((f[2], f[3]), (f[4], f[5])) if f else ():
                    twin = twins.get(pointer)
                    how = re.sub(r"\b(nonnull|noundef) |\bdereferenceable\(\d+\) ", "", how) if twin else how
                    spaces += ".p256" if twin else ".p0"
                    sides.append(f"{GS if twin else 'ptr'} {how}{twin or pointer}")
                if "256" in spaces:
                    kinds.add(spaces)
                    line = f"{f[1]}@llvm.memcpy{spaces}.i64({sides[0]}, {sides[1]}{f[6]}"
            out.append(line)
        return "\n".join(out)

    text = re.sub(r'^define [^\n]*\.one"\(.*?^\}\n', one, text, flags=re.DOTALL | re.MULTILINE)
    for symbol in sorted(called):
        old = re.search(rf"^define [^\n]*{re.escape(symbol)}\(.*?^\}}\n", text, re.DOTALL | re.MULTILINE)
        head = re.sub(r" !guid !\d+", "", old[0].split("\n", 1)[0]).replace(symbol + "(ptr ", symbol[:-1] + f'.gs"({GS} ', 1)
        copy = one([head + "\n" + old[0].split("\n", 1)[1]], "%0")
        text = text.replace(old[0], copy + old[0], 1)
    at = text.index("\ndefine ")
    symbols = [f"@{n} = external dso_local global [0 x i8], align 16\n" for n in low]
    symbols += [f"@{n} = external dso_local addrspace(256) global [0 x i8], align 16\n" for n in segment]
    text = text[:at] + "\n" + "".join(symbols) + text[at:]
    for k in sorted(kinds):
        a, b = (GS if s == "p256" else "ptr" for s in k[1:].split("."))
        text += f"declare void @llvm.memcpy{k}.i64({a}, {b}, i64, i1)\n"
    return text, counts
