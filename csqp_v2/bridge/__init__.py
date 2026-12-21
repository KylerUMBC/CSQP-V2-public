# csqp_v2.bridge – Retrieval-guided bridge:  language ↔ kernel
#
# Layer 1: propose_from_retrieval – HDC/template-based retrieval
# Layer 2: patterns – structural pattern extraction from expressions
# Layer 3: hints – SearchGuidance (soft constraints + validation)
# Layer 4: guided_search – two-phase hint-guided synthesis
# Layer 5: enc_sym / dec_sym – learned encoder/decoder (Phase 6)
# Layer 6: comp_loss – compositional consistency L_comp (Phase 6)
# Layer 7: bridge_trainer – joint training loop (Phase 6)
# Layer 8: promotion_map – semantic promotion F: W→B (Phase 6)

from .patterns import (
    StructuralPattern,
    extract_pattern,
    extract_patterns,
    generalize_patterns,
)

from .hints import (
    SearchHint,
    SearchGuidance,
    EMPTY_GUIDANCE,
    patterns_to_guidance,
    validate_guidance,
)

from .guided_search import (
    GuidedSynthResult,
    synthesize_guided,
    ab_compare,
)

from .propose import (
    Proposal,
    propose_from_retrieval,
    propose_math_template,
    propose_code_idiom,
    proposals_to_guidance,
    exprs_to_guidance,
    bridge_solve,
    bridge_solve_from_proposals,
    bridge_solve_from_exprs,
    clear_pattern_cache,
)

from .integration import (
    BridgeContext,
    BridgeABResult,
    BridgeABSummary,
    solve_with_bridge,
    macro_guided_solve,
    feedback_loop,
    bridge_ab_evaluate,
)

# Phase 6: Learned bridge components
from .enc_sym import EncSym
from .dec_sym import DecSym
from .cycle_loss import cycle_consistency_loss
from .comp_loss import CompositionOperator, compositional_consistency_loss
from .bridge_trainer import BridgeTrainer, TrainingConfig, TrainingResult
from .promotion_map import SemanticPromotionMap
