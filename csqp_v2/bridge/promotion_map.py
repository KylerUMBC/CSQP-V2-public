"""
promotion_map.py
----------------
Semantic Promotion Map F: W → B.

F(G) = β(enc_sym(summary(G))) — the learned promotion map from §3.5.

Maps a weave DAG to a bucket assignment in the anchor lattice by:
1. Computing the canonical summary of the weave
2. Encoding it with the learned encoder
3. Projecting to bipolar space
4. Bucketizing via the anchor lattice
"""
from __future__ import annotations

from typing import List, Optional, TYPE_CHECKING

import torch
import numpy as np

from .enc_sym import EncSym

if TYPE_CHECKING:
    from ..weave.dag import WeaveDAG
    from ..anchor.program_lattice import ProgramAnchorLattice


class SemanticPromotionMap:
    """Learned promotion map F: WeaveDAG → bucket_id.

    Uses the learned encoder to embed weave summaries, then bucketizes
    via the anchor lattice.
    """

    def __init__(
        self,
        enc: EncSym,
        lattice: "ProgramAnchorLattice",
    ) -> None:
        self.enc = enc
        self.lattice = lattice

    def _summary_to_hvec(self, summary_str: str) -> np.ndarray:
        """Encode a summary string to an HDC-compatible vector.

        Projects learned embedding to bipolar space and converts to numpy.
        """
        self.enc.eval()
        with torch.no_grad():
            z = self.enc.encode_single(summary_str)
            # Project to higher dimension by tiling + sign for HDC compatibility
            from ..hdc.vectors import get_dimension
            d_hdc = get_dimension()
            d_enc = z.size(0)

            # Repeat and add noise for dimensionality expansion
            reps = (d_hdc + d_enc - 1) // d_enc
            expanded = z.repeat(reps)[:d_hdc]
            bipolar = torch.sign(expanded).cpu().numpy().astype(np.int8)
            # Ensure no zeros
            bipolar[bipolar == 0] = 1
            return bipolar

    def promote(self, weave: "WeaveDAG") -> int:
        """Map a weave DAG to a bucket assignment.

        Args:
            weave: A WeaveDAG instance.

        Returns:
            Bucket ID at level 0 (coarsest level).
        """
        from ..weave.summary import summary as weave_summary
        s = weave_summary(weave)
        hvec = self._summary_to_hvec(s)
        return self.lattice.bucket(hvec, level=0)

    def promote_batch(self, weaves: List["WeaveDAG"]) -> List[int]:
        """Map a batch of weave DAGs to bucket assignments.

        Args:
            weaves: List of WeaveDAG instances.

        Returns:
            List of bucket IDs.
        """
        return [self.promote(w) for w in weaves]

    def embed(self, weave: "WeaveDAG") -> torch.Tensor:
        """Get the continuous embedding of a weave DAG.

        Returns:
            Tensor of shape (embed_dim,).
        """
        from ..weave.summary import summary as weave_summary
        s = weave_summary(weave)
        self.enc.eval()
        with torch.no_grad():
            return self.enc.encode_single(s)

    def embed_batch(self, weaves: List["WeaveDAG"]) -> torch.Tensor:
        """Get continuous embeddings for a batch.

        Returns:
            Tensor of shape (B, embed_dim).
        """
        from ..weave.summary import summary as weave_summary
        summaries = [weave_summary(w) for w in weaves]
        self.enc.eval()
        with torch.no_grad():
            return self.enc(summaries)

    def similarity(self, w1: "WeaveDAG", w2: "WeaveDAG") -> float:
        """Cosine similarity between two weave DAGs in learned space."""
        z1 = self.embed(w1)
        z2 = self.embed(w2)
        cos = torch.nn.functional.cosine_similarity(z1.unsqueeze(0), z2.unsqueeze(0))
        return cos.item()
