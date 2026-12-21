# CSQP V1: A Verified Symbolic Kernel for Program Synthesis with Macro Induction and Pattern-Guided Search

**Kyler Gelissen** — Draft, March 2026

---

## Abstract

We present CSQP V1, a program synthesis system built around a verified symbolic kernel with
observational equivalence pruning, automatic macro induction, pattern-guided search, and
persistent hyperdimensional memory. V1 is explicitly scoped as the *symbolic substrate* of a
larger framework — it establishes the components that must be correct before a continuous
semantic layer can be meaningfully coupled to them. We report results across three synthesis
domains (function synthesis, boolean circuit synthesis, and differential equation solving) and
identify the precise technical gaps that separate V1 from the full CSQP architecture described
in prior design documents. The primary contributions are: (1) a verified, AC-canonical,
hash-consed AST kernel with OEQ pruning that achieves 2.4x aggregate search reduction scaling
to 3x on complex tasks; (2) a frequency-based macro induction loop achieving 81.7% expansion
reduction across sessions with vocabulary convergence at 15 macros; (3) a structural
pattern-guided beam search demonstrating 6.62x mean speedup and 99x peak over unguided
synthesis; and (4) a persistent HDC-encoded program memory achieving 30/30 warm-start
zero-cost transfers. We document where current mechanisms are statistical proxies for the
formal constructs V2 must instantiate, most critically in the coupling between the continuous
semantic layer and the discrete symbolic enumeration.

---

## 1. Introduction

The central tension in automated reasoning is between *verifiability* and *learnability*.
Pure symbolic systems — theorem provers, SAT solvers, synthesis engines — produce outputs
whose correctness can be formally guaranteed, but they cannot learn from experience; each
problem is solved from scratch using fixed rules. Statistical systems — large language models,
neural program synthesizers — accumulate structured knowledge across many examples, but their
outputs carry no formal guarantees and their internal representations resist compositional
analysis.

The long-term CSQP project is an attempt to resolve this tension without compromise on either
side. The design (laid out fully in the companion design document) centers on a fixed verified
kernel — a symbolic engine whose rules do not change during learning — coupled to a continuous
semantic space governed by a compositional consistency constraint. Learning happens not by
adjusting the kernel but by inducting verified derivations into a growing library of
abstractions, each of which compiles back to kernel primitives and inherits their correctness
guarantees. The result is a system whose abstractions are *endogenous* — discovered from its
own verified reasoning — and whose generality is constrained by formal geometric conditions
rather than statistical regularization.

CSQP V1 does not implement the full architecture. It builds and validates the symbolic
substrate: the kernel, the search engine, the macro library, and the program memory.
It implements a preliminary coupling between the continuous and symbolic layers through a
mechanism we call the *bridge* — StructuralPattern statistics extracted from solved programs
converted to soft search hints. This is explicitly a statistical proxy for the anchor-localized
proposal generator the full design requires, and we name the gap clearly. V1's contribution is
establishing what the substrate must look like and measuring how well each component performs
in isolation and in combination.

We evaluate across three domains chosen to stress different aspects of the system:

- **Function synthesis** (integer arithmetic and conditionals) — the primary domain; tests
  OEQ pruning, macro induction, and bridge guidance.
- **Boolean circuit synthesis** — tests CEGIS, transfer via truth-table similarity, and
  adaptive curriculum ordering.
- **Differential equation solving** — tests the verify pipeline and bridge guidance in a
  strategy-selection context.

All results are reproducible from `poc_demo.ipynb`. No trained weights are used anywhere;
every returned solution is formally verified against its specification.

---

## 2. Related Work

**Program synthesis.** Bottom-up enumeration with observational equivalence pruning is
well-established [Udupa et al. 2013, Alur et al. 2013]. Our implementation follows the
signature-first approach of STUN [Alur et al. 2017] and EUSolver. The contribution here is
not novelty in the pruning technique but in demonstrating how it composes with macro
expansion and pattern guidance.

**Library learning.** DreamCoder [Ellis et al. 2021] is the closest prior work: it discovers
reusable program abstractions via wake/sleep phases with Bayesian compression and refactoring.
CSQP V1's macro induction is simpler — frequency-based promotion of concrete subtrees with
an LGG generalization step. The critical difference we encountered is that LGG on observational
signatures (what V1 uses) cannot find parametric abstractions, because semantically distinct
expressions sharing structure map to different signature classes. V2's resolution — structural
quotienting within anchor-local equivalence classes — is closer to DreamCoder's version space
abstraction, but constrained by the compositional consistency requirement rather than Bayesian
compression.

**Counterexample-guided inductive synthesis.** CEGIS [Solar-Lezama 2008] is a foundational
technique. Our implementation adds exact-transfer scoring (truth-table matching up to variable
permutations and complement) as a prior step, using CEGIS only when memory-based transfer
fails. The combination is natural but, to our knowledge, not previously benchmarked with this
specific transfer prior.

**Hyperdimensional computing.** HDC for program representation [Kanerva 2009, Neubert et al.
2021] is an active area. Our program memory follows the bipolar binding-and-bundling approach
with a two-channel encoder (content + positional). The key unrealized step for V2 is using the
HDC space to *constrain synthesis proposals* rather than only to retrieve similar past programs.

---

## 3. System Overview

CSQP V1 consists of five coupled components:

```
 ┌─────────────────────────────────────────────────────┐
 │                 Symbolic Kernel                     │
 │  Hash-consed AST · AC-canonical · OEQ pruning       │
 └────────────────────────┬────────────────────────────┘
                          │ expressions / solutions
          ┌───────────────┼───────────────────┐
          ▼               ▼                   ▼
  ┌───────────────┐  ┌──────────┐   ┌─────────────────┐
  │ Macro Library │  │  CEGIS   │   │ Program Memory  │
  │  LGG + freq  │  │  boolean │   │  HDC + persist  │
  └───────┬───────┘  └────┬─────┘   └────────┬────────┘
          │               │                   │
          └───────────────┼───────────────────┘
                          │ patterns / hints
                          ▼
                 ┌─────────────────┐
                 │     Bridge      │
                 │StructuralPattern│
                 │ → SearchGuidance│
                 └─────────────────┘
```

The kernel is the only component that never changes. Everything else learns from the kernel's
verified outputs. The bridge is the preliminary coupling between what the memory has observed
(StructuralPatterns) and how the kernel searches (SearchGuidance soft hints). This coupling
is explicitly temporary; Section 8 describes what must replace it.

---

## 4. The Symbolic Kernel

### 4.1 AST Representation

Every expression is an immutable, hash-consed node. Structural identity implies reference
identity: `Add(x, 3)` and any other `Add(x, 3)` constructed anywhere in the system share a
single object. Commutative operators (`Add`, `Mul`, `And`, `Or`) are stored in sorted
canonical order. Associative operators are flattened. The result is an AC-canonical form where
syntactically equivalent expressions have identical Merkle hashes and are literally the same
Python object.

This is not merely an implementation convenience. It makes observational equivalence pruning
correct by construction: if two candidate programs are syntactically identical under
AC-canonicalization, they are guaranteed to behave identically on any input, so exactly one
need be kept.

### 4.2 Observational Equivalence Pruning

The synthesizer maintains a *signature table* mapping each expression's observed behavior
(output vector on a probe input set) to the smallest expression with that behavior. Before
enumerating at size *s*, all expressions of size *s-1* are indexed by signature. At size *s*,
any candidate expression whose signature already appears in the table is discarded — it cannot
contribute any behavior the table's representative doesn't already provide.

This is the *signature-first* or *sig-first* strategy: the search is organized by semantic
equivalence class, not syntactic enumeration order.

**Results.** Comparing synthesis with vs. without OEQ pruning across 10 integer tasks:

| Task | With OEQ | Without OEQ | Speedup |
|---|---|---|---|
| identity | 10 | 10 | 1.0x |
| double | 19 | 19 | 1.0x |
| square | 38 | 44 | 1.2x |
| cube | 443 | 1,312 | **3.0x** |
| cond_square | 1,880 | 4,790 | **2.5x** |
| **Aggregate** | **2,811** | **6,688** | **2.4x** |

The benefit scales with task complexity as expected. Simple tasks that solve at depth ≤ 3
see no benefit; complex tasks with If0 branching and depth ≥ 5 see 2.5–3x. The scaling
behavior is important: OEQ pruning's advantage grows with semantic redundancy in the search
space, which grows with operator arity and program depth. At the task sizes V2 will target,
OEQ pruning becomes a prerequisite, not an optimization.

---

## 5. Macro Induction

### 5.1 Design

After solving a batch of tasks, the synthesizer's expression history is scanned for recurring
subexpressions. A *macro* is a reusable subexpression that, when added to the operator
vocabulary, reduces the per-task search cost by allowing the enumerator to treat it as an
atomic node rather than reconstructing it from primitives each time.

V1 implements two promotion pathways:

**Frequency-based promotion (working):** Scan all solved expressions for subtrees appearing
≥ 3 times across distinct solutions. Wrap each as a zero-parameter `Macro(name, params=(),
body=e)`. Estimate compression gain = (freq × nodes_saved). Promote if gain > 0.

**LGG-based generalization (partial):** Cluster expressions by observational signature
(`quotient_by_sig`), apply Least General Generalization within each cluster to extract a
parameterized schema `G_hat` such that for all members `G_i`, there exists substitution `σ_i`
with `σ_i(G_hat) = G_i`. Promote `G_hat` as a parametric macro.

### 5.2 The LGG Pipeline Limitation

The LGG pathway is implemented but fails to discover parametric macros in practice. The
reason is a design mismatch: `quotient_by_sig` groups expressions by *observational* behavior
on a probe set. Concrete repeated subtrees like `x*x` appearing identically across solutions
each have a unique observational signature (they compute the same thing, but their signatures
index a single expression, not a class of expressions). They form size-1 classes, which fail
the `min_members=2` gate before LGG is even invoked.

This is not a bug in the LGG implementation — it is a fundamental mismatch between
observational equivalence (the right criterion for *search pruning*) and structural similarity
(the right criterion for *abstraction induction*). These are different relations and cannot be
collapsed.

The V2 fix requires quotienting by *structural similarity within an anchor bucket* rather than
by observational equivalence. Two expressions `G_1`, `G_2` enter the same equivalence class if
they are graph-isomorphic up to variable renaming *and* their embeddings lie within the same
anchor neighborhood. This is anchor-local structural equivalence — the specific construction
described in the design document.

### 5.3 Results

Three-session macro compounding benchmark (all 32 function synthesis tasks):

| Session | Total expansions | vs. baseline | Active macros |
|---|---|---|---|
| 1 — generic synthesis + discover | 2,062,925 | — | 10 |
| 2 — synthesize with macros | 377,896 | **−81.7%** | 15 |
| 3 — synthesize with macros | 377,896 | **−81.7%** | 15 (converged) |

Wall time: 78s → 11s → 9s. The macro vocabulary converges after one discovery session — no
new macros emerge in session 3. This *vocabulary fixpoint* is an interesting emergent
property: 15 macros is apparently the stable basis for this task distribution. Whether the
fixpoint shifts under a harder task distribution, and whether parametric macros would raise it,
are V2 questions.

Session 1 discovers 10 macros: `x*x`, `x*3`, `x-1`, `x*x*x`, `x+1`, `x*x+1`, `2*x*x`, and
three conditional fragments. Session 2 adds 5 more from richer composed solutions.

---

## 6. Pattern-Guided Search

### 6.1 The Bridge

The *bridge* is the mechanism by which experience with solved programs influences how the
synthesizer searches for new ones. It has four layers:

1. **StructuralPattern extraction** (`patterns.py`): After a program is solved, walk its AST
   once and collect statistics: operator frequencies, total node count, max depth, average
   depth, root operator, constants used, child operator sets, conditional presence, nesting
   depth, absent operators. Store as a frozen dataclass.

2. **Pattern aggregation** (`patterns.py`): Across a context of solved programs, aggregate
   StructuralPatterns by taking medians of numeric fields and unions/modes of categorical
   fields. Produces a single `StructuralPattern` representing the "typical" structure of
   programs solved so far.

3. **Guidance generation** (`hints.py`): Convert the aggregated StructuralPattern to a
   `SearchGuidance` bundle: `op_weights` (reorder the enumerator's operator priority),
   `depth_soft_cap` (discourage paths beyond median depth), `preferred_constants` (augment
   leaf generation), `deprioritized_ops`, `preferred_root_op`.

4. **Guided beam search** (`guided_search.py`): Two-phase search. Phase 1: enumerate with
   hint-reordered operators up to `guided_budget_fraction` of the total expansion budget.
   Phase 2: fall back to unguided enumeration on the remaining budget. Guarantees
   no regression in solve rate.

### 6.2 Results

A/B benchmark protocol: 12 train tasks solved generically and fed cumulatively into a
`BridgeContext` (no pre-seeding with handcrafted macros). Then `bridge_ab_evaluate()` on 20
held-out test tasks with `cumulative=True`.

| Task | Generic expansions | Guided expansions | Speedup |
|---|---|---|---|
| `polynomial_sign` | 9,231 | 93 | **99.26x** |
| `nested_cond` | 960,506 | 183,627 | 5.23x |
| `nested_if` | 969,573 | 185,728 | 5.22x |
| `cond_cube` | 33,099 | 6,633 | 4.99x |
| … 10 tasks hurt | … | … | 0.7–0.99x |
| **Total / Mean** | 2,052,432 | 450,112 | **6.62x** |

Tasks where guidance helped: 14/20. All 20 tasks solved by both methods. The guidance hurts
slightly on 6 purely arithmetic tasks (`quartic`, `sum_squares`, etc.) because the training
context is If0-rich and mildly deprioritises arithmetic-only combinations. The two-phase
fallback bounds the regression.

The 99x peak on `polynomial_sign` is the sharpest result: the aggregated context from 12
training tasks predicts near-exactly that solutions to this problem are conditionals over
polynomial subexpressions, and the guidance focuses the beam accordingly.

### 6.3 What the Bridge Is Not

The bridge is a *statistical heuristic*, not the formal construct the CSQP design requires.
`SearchGuidance` reweights the enumerator's operator enumeration order — it is not a hard
constraint on which candidates are generated. Nothing prevents the guided search from
generating candidate expressions whose embeddings lie far from the current anchor neighborhood.
Nothing enforces the compositional consistency property `F(G1∘G2) ≈ F(G1)⊗F(G2)`.

In geometric terms: the bridge is a soft local bias applied to an otherwise unconstrained
global search. The full design requires the search to operate *within* a region defined by the
intersection of the anchor neighborhood and the compositional consistency condition. That is a
fundamentally different architecture, described in Section 8.

---

## 7. Persistent Memory and Transfer

### 7.1 Program Memory

Every solved program is encoded into a 10,000-dimensional ±1 bipolar (HDC) vector using a
two-channel encoder:
- **Content channel:** IDF-weighted, orderless bundling of operator symbol vectors.
- **Structural channel:** Positional binding of operator vectors at tree positions.

Encoded vectors are stored in a `ProgramMemory` object with a corresponding JSONL record
(expression, domain, task name, solve metadata). The memory serializes to disk via `save()`
and restores exactly via `load()`.

For boolean synthesis, the memory additionally stores truth tables and checks three transfer
conditions in order of cost: exact truth-table match, variable permutation match (n!
permutations checked against stored tables), complement (Not-wrapping).

### 7.2 Results — Boolean Transfer (30 Tasks)

Sequential solving (each solved task fed into memory before the next):

| Metric | Value |
|---|---|
| Tasks solved — all strategies | 30 / 30 |
| Zero-cost transfers (cold) | 10 / 30 |
| Peak speedup | **18,051x** (`minority3`, complement detection) |
| Mean speedup | 902x |
| Median speedup | 1.1x |

The median of 1.1x reflects that easy tasks (2-input gates) solve in <100 expansions cold,
leaving no room for improvement. The signal is in the zero-cost transfers and the peak, both
of which reflect the memory genuinely recognizing task structure rather than incidentally
finding a shorter search path.

**Warm-start (load saved memory, re-run all 30 tasks):**

| Metric | Cold | Warm |
|---|---|---|
| Zero-cost transfers | 10 / 30 | **30 / 30** |
| Median speedup | 1.1x | **1,302x** |
| Total expansions | ~500,000 | **~385** |

30/30 tasks, ~385 total expansions. This is the clearest result in V1: once the system has
solved a task set once and persisted the memory, re-solving is essentially free. The memory
has encoded the structure of the task distribution, not just individual solutions.

### 7.3 CEGIS

For boolean synthesis, when memory-based transfer fails, the system falls back to
counterexample-guided inductive synthesis. A small seed set of inputs is used to constrain
the synthesis problem; failed verification generates a new counterexample, which is added to
the constraint set, and synthesis restarts.

**CEGIS is situational.** On tasks with algebraic structure (parity functions, multiplexers):

| Task | CEGIS speedup | Rounds | CEs |
|---|---|---|---|
| `even_parity_4` | **5.6x** | 4 | 4 |
| `mux_chain` | 2.1x | 4 | 4 |
| `comparator_eq_2bit` | 1.7x | 9 | 9 |

Overall median CEGIS speedup: **0.88x**. On average CEGIS adds overhead that is not recovered.
The reason: on random boolean functions, early counterexamples provide little structural
information about the solution. CEGIS is most valuable as a *refinement layer* applied to tasks
when a retrieved candidate nearly-but-not-quite satisfies the specification — not as a
standalone primary synthesizer.

**Diverse counterexample selection** (max min-Hamming to existing seeds) does not outperform
naive first-failing selection:

| | Diverse | Naive |
|---|---|---|
| Mean rounds | 5.30 | **5.03** |
| Total expansions | 215,463 | **174,230** |
| Task wins | 1/30 | **8/30** |

On 2–4 binary variable tasks, the Hamming space is too small for diversity to be meaningful.
This would likely reverse with 8+ variable tasks or in continuous domains.

---

## 8. What V1 Reveals: Lessons for V2

V1 was built under the assumption that each component could be developed and validated
independently and later integrated. That assumption was mostly correct for the kernel, memory,
and CEGIS, but it produced a critical structural failure in the two places where continuous
and symbolic computation must be tightly coupled: macro induction and search guidance.

### 8.1 The Decoupling Problem

In V1, the HDC encoding layer and the synthesis kernel are effectively two separate systems.
The memory encodes solved programs in continuous space for retrieval. The bridge extracts
structural statistics from solved programs and converts them to soft search hints. These are
two different, ad hoc coupling mechanisms, neither of which enforces any geometric consistency
between the continuous and symbolic worlds.

The full CSQP design specifies a single formal coupling: the *semantic promotion map*
`F: W → B` must be an approximate homomorphism between the symbolic algebra `(W, ∘)` and the
semantic algebra `(B, ⊗)`, i.e., `F(G1 ∘ G2) ≈ F(G1) ⊗ F(G2)`. V1 has no mechanism that
enforces or even measures this condition. The bridge's soft hints are not a relaxation of it —
they are a different idea entirely (statistical pattern matching rather than geometric
constraint satisfaction).

### 8.2 Three Concrete Gaps

**Gap 1 — Anchor-localized proposal generation.** In V1, synthesis proposals are generated
uniformly over the operator vocabulary (with soft hint reweighting). In the full design,
proposals must be *anchor-localized*: the continuous embedding of a candidate expression is
checked against the current anchor bucket neighborhood, and candidates outside the
neighborhood are deprioritized before symbolic verification. This makes the anchor lattice an
active constraint on the search, not a passive retrieval index. Concretely: when synthesizing
a program whose specification maps to anchor bucket `b`, the enumerator should preferentially
explore operator combinations whose embeddings fall within `N(b)`. The bridge's `op_weights`
is a rough simulation of this, but without the geometric check.

**Gap 2 — Structural quotienting for macro induction.** The LGG pipeline in V1 groups
expressions by observational signature — a semantics-based equivalence relation. The full
design requires grouping by *structural similarity within an anchor bucket* — a syntax-based
relation constrained by geometric locality. These are different relations. Semantically
equivalent expressions have the same observational signature but potentially very different
structures. Structurally similar expressions within an anchor region may compute differently
but share enough structural pattern to yield a useful parametric abstraction. Most critically:
concrete repeated subtrees like `x*x` that appear identically across solutions each produce
unique observational signatures, so they are *invisible* to signature-based quotienting as
abstraction candidates. Anchor-local structural quotienting would find them immediately.

**Gap 3 — Weave structure.** V1 operates on flat expression trees (ASTs). The full design
requires *weaves* — verified derivation DAGs where edges encode which rule applications
produced each node. Weave composition `G1 ∘ G2` (connecting output interfaces of `G1` to
input interfaces of `G2`) is the symbolic operation the compositional consistency constraint
is defined over. Without weave structure, the constraint `F(G1 ∘ G2) ≈ F(G1) ⊗ F(G2)`
cannot be stated, let alone enforced. The kernel already tracks enough information to construct
weaves, but the DAG representation and interface layer have not been implemented.

### 8.3 Reframing V1's Contributions

V1's actual contribution is not a working CSQP system. It is:

1. A *verified symbolic substrate* — the kernel is correct, the OEQ pruning is correct,
   solutions are formally verified. This is the non-negotiable foundation that V2 builds on.

2. A *boundary map* — the experiments precisely locate where each component performs well in
   isolation and where the absence of formal coupling causes breakdown. The LGG failure is the
   clearest case: it fails not because of an implementation error but because the wrong
   equivalence relation was used, which is only visible in retrospect once the full design is
   understood.

3. An *empirical baseline* — every V2 mechanism (anchor-localized proposals, structural
   quotienting, compositional consistency gate) should be benchmarked against V1's numbers.
   6.62x mean bridge speedup, 81.7% macro expansion reduction, 30/30 warm-start transfers
   are concrete targets to exceed.

---

## 9. Experimental Summary

### 9.1 Key Numbers

| Result | Value |
|---|---|
| Boolean tasks solved | 30 / 30 |
| ODE problems solved + verified | 117 / 117 |
| OEQ pruning aggregate speedup | 2.4x (peak 3.0x) |
| Bridge A/B — mean speedup | **6.62x** |
| Bridge A/B — peak speedup | **99.26x** (`polynomial_sign`) |
| Bridge A/B — tasks guided | 14 / 20 |
| Macro compounding — expansion reduction | **81.7%** (session 1 → 2) |
| Macro vocabulary at convergence | 15 macros |
| Zero-cost transfers (warm-start) | **30 / 30** |
| Warm-start median speedup | 1,302x |
| Peak transfer speedup | 18,051x (`minority3`) |
| CEGIS peak speedup | 5.6x (`even_parity_4`) |
| CEGIS median speedup | 0.88x (adds overhead on average) |
| Test suite | 846 tests, all passing |

### 9.2 Ablations That Returned Null Results

Three ablations produced null or negative results, each informative:

- **Diverse CE selection vs. naive:** Naive wins (174K vs. 215K expansions, 8/30 vs. 1/30
  task wins). The Hamming space for 2–4 variable functions is too small for diversity to carry
  information. Expected to reverse at 8+ variables.

- **Adaptive curriculum vs. fixed ordering:** Dead heat (133K vs. 123K expansions, same
  transfers). The 30-task set is dense enough with complement pairs that transfer opportunities
  arise in either order. Adaptive ordering requires a larger, sparser task graph to show
  benefit.

- **LGG parametric macros:** Zero parametric macros discovered. See Section 5.2 for the
  structural reason. Not a null result about the utility of parametric macros — a null result
  about using observational signatures as the quotienting equivalence relation.

---

## 10. Conclusion

CSQP V1 builds and validates the symbolic substrate for a system that does not yet exist in
its intended form. The kernel is correct. The OEQ pruning scales as expected. The macro
compounding and warm-start transfer results demonstrate that persistent learning is achievable
in a fully verifiable system. The bridge shows that continuous-to-symbolic coupling can
accelerate search meaningfully even when implemented as a statistical heuristic.

What V1 cannot do — and deliberately does not claim — is operate with synthesis proposals
constrained by anchor-local geometry, induct parametric macros via structural quotienting, or
enforce the compositional consistency condition that gives the full CSQP design its formal
character. These are the three concrete engineering targets for V2.

The principal lesson from building V1 is that the distinction between *observational
equivalence* (the right criterion for search pruning) and *structural similarity within an
anchor region* (the right criterion for abstraction induction) is not merely terminological.
They are genuinely different relations, and conflating them — as V1's LGG pipeline did —
produces a system that is correct as a synthesizer but broken as a learner. Getting that
distinction right is what V2 is for.

---

## Appendix: Implementation Notes

- **Language:** Pure Python 3.13. No neural network frameworks. No trained weights.
- **Repository:** `CSQP-V1/csqp/`
- **Key modules:**
  - `csqp/kernel/` — AST nodes, hash-consing, AC-normalization, Merkle hashing
  - `csqp/search/` — bottom-up enumerator, OEQ pruning, macro library, lifecycle
  - `csqp/bridge/` — StructuralPattern, SearchGuidance, guided beam search, integration
  - `csqp/tasks/` — boolean synthesis, function synthesis tasks, ODE problems
  - `csqp/hdc/` — hypervector encoder, anchor index, program memory
- **Reproducibility:** All benchmark results in `poc_demo.ipynb`. Run cells in order;
  no external data dependencies for synthesis and boolean domains.
- **Test suite:** `pytest csqp/tests/` — 846 tests.
