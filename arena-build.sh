#!/usr/bin/env bash
# Builds ./leaner for the Lean Kernel Arena, inside its `nix develop` shell. That has elan, Python 3.14 and
# GCC's libraries. Blood and LLVM come from their releases, for this build alone.
set -euo pipefail
cd "$(dirname "$0")"
BLOOD=0.0.28
BLOOD_SHA256=6722f48ec0407017595c0539682077132385607710f1657e3766884a6483365b
# Clang 23 miscompiles some loops before 23.1.8, as Blood warns. nixpkgs had only 23.1.7 on 2026-12-30.
LLVM=23.1.8
LLVM_SHA256=d14d3b1a4aa77813d489e79ea27c9dd8f9d560f6be416ece307dffaf8e3a4c0b
LEAN=leanprover/lean4:v4.37.1   # only exports Init, which the profile is trained on

tools=$PWD/.tools
rm -rf "$tools"
mkdir -p "$tools/blood" "$tools/llvm" "$tools/cc" "$tools/no-sysroot"

fetch() {   # URL SHA256 FILE
  curl -fsSL --retry 3 -o "$3" "$1"
  echo "$2  $3" | sha256sum -c --quiet
}
fetch "https://github.com/anomalyco/blood/releases/download/v$BLOOD/blood-$BLOOD-linux-x86_64.tar.gz" \
  "$BLOOD_SHA256" "$tools/blood.tar.gz" &
fetch "https://github.com/llvm/llvm-project/releases/download/llvmorg-$LLVM/LLVM-$LLVM-Linux-X64.tar.zst" \
  "$LLVM_SHA256" "$tools/llvm.tar.zst"
wait $!
tar -xzf "$tools/blood.tar.gz" -C "$tools/blood"
blood=$(find "$tools/blood" -name blood -type f -perm -u+x -print -quit)
# The shell has no zstd, but Python 3.14 reads it. Of 8 GB only these are needed.
python3 - "$tools/llvm.tar.zst" "$tools/llvm" <<'PY'
import re, sys, tarfile
from compression import zstd
wanted = re.compile(r"[^/]+/(bin/(clang|clang-\d+|lld|ld\.lld|llvm-profdata)|lib/clang/.+)")
large_window = {zstd.DecompressionParameter.window_log_max: 31}
with zstd.open(sys.argv[1], options=large_window) as data, tarfile.open(fileobj=data, mode="r|") as archive:
    for member in archive:
        if wanted.fullmatch(member.name):
            member.name = member.name.split("/", 1)[1]
            archive.extract(member, sys.argv[2], filter="data")
PY
rm "$tools/llvm.tar.zst"

# LLVM's Clang looks for a C library and GCC in /usr. This gives it those of the shell, and nothing else.
# Not every call has a use for all of it, which -Werror must not be about.
nix=$NIX_CC/nix-support
libc=$(cat "$nix/orig-libc")/lib
{
  printf '#!/bin/sh\nexec %s -Wno-unused-command-line-argument' "$tools/llvm/bin/clang"
  printf ' --sysroot=%s --gcc-toolchain=%s' "$tools/no-sysroot" "$(cat "$nix/orig-cc")"
  printf ' %s' "$(cat "$nix/libc-crt1-cflags")" "$(cat "$nix/libc-cflags")" "$(cat "$nix/cc-ldflags")"
  printf ' -L%s -Wl,-rpath,%s -Wl,-dynamic-linker,%s "$@"\n' "$libc" "$libc" "$(cat "$nix/dynamic-linker")"
} > "$tools/cc/clang"
chmod +x "$tools/cc/clang"

elan toolchain install "$LEAN" || true   # fails if it is there already
lean=$(elan run "$LEAN" lean --print-prefix)
# Lean's bin has a Clang too, so the one above comes first.
PATH="$tools/cc:$lean/bin:$PATH" python3 scripts/build_optimized.py --auto-isa --blood "$blood" --clang "$tools/cc/clang" -o leaner
