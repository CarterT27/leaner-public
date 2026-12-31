import LeanExport.Basic
open Lean

-- Use the normal export roots except for Lean's placeholder axiom. If a
-- selected declaration actually references sorryAx it is exported as a
-- dependency, and the strict axiom checks in the harness will fail.
def main : IO Unit := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{module := `Init}] {}
  let roots := env.constants.toList.map Prod.fst |>.filter fun n =>
    !n.isInternal && n != `sorryAx
  LeanExport.dumpEnv env (some roots) []
