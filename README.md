# leaner

A Lean 4 proof checker written in [Blood](https://blood-lang.org). It reads exports of [lean4export](https://github.com/leanprover/lean4export) in formats 3.1 and 3.2.

```sh
blood build --release --opt 3 --lto thin -o ./leaner      # Blood 0.0.28, Linux x86-64
./leaner check export.ndjson --threads 8
```

Exit 0 means accepted, 1 rejected and 2 declined. Axioms other than `propext`, `Classical.choice` and `Quot.sound` are refused unless `--permit-axiom NAME` or `--allow-all-axioms` is given.

[arena-build.sh](arena-build.sh) is the build for the [Lean Kernel Arena](https://arena.lean-lang.org).

A fast engine (`src/hc.blood`) tries each declaration first. It can only accept one or pass it on: every rejection comes from the type checker in `src/tc.blood`. There is no formal proof that leaner is sound.

## License

Copyright 2026 Carter Tran. Licensed under the [Apache License 2.0](LICENSE).
