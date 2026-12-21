# csqp/search package — program synthesis via enumeration + abstraction

from .enumerator import (
    enumerate_exprs,
    synthesize,
    synth_report,
    SynthResult,
    DEFAULT_CONSTS,
    DEFAULT_OPS,
    DEFAULT_VARS,
)

from .subtrees import (
    extract_subtrees,
    SubtreeContext,
    build_frequency_map,
    top_subtrees,
    SubtreeInfo,
)

from .quotient import (
    compute_sig,
    quotient_by_sig,
    nontrivial_classes,
    EquivClass,
    PROBE_SET,
)

from .lgg import (
    lgg,
    lgg_multi,
    LGGResult,
    concrete_size,
)

from .macros import (
    Macro,
    BUILTIN_MACROS,
    builtin_macro_library,
    is_nontrivial,
    accept_macro,
    discover_macros,
    expand_macro_leaves,
    synthesize_with_macros,
    MacroSynthResult,
    macro_comparison_report,
    holdout_evaluate,
    HoldoutResult,
)

from .library import (
    MacroRecord,
    MacroLibrary,
    library_from_macros,
)

from .lifecycle import (
    stage1_accept,
    stage2_validate,
    stage2_validate_guided,
    promote_candidates,
    check_demotion,
    update_library,
    discover_and_promote,
)

from .evaluate import (
    ab_evaluate,
    compute_summary,
    TaskABResult,
    ABSummary,
    evaluate_library,
    batch_ab,
)