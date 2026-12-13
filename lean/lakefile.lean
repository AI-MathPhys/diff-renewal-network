import Lake
open Lake DSL

package «diff-renewal-network» where
  version := v!"1.2.3"
  description := "Lean 4 formalization of 'Differentiable renewal networks for learning interpretable non-Markovian dynamics'"
  keywords := #["renewal-networks", "semi-markov", "sensitivity-compression", "phase-type", "formalization"]
  license := "MIT"

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.30.0"

@[default_target]
lean_lib DRN where
  roots := #[`DRN]
