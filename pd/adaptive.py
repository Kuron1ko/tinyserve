"""Page-aligned prefill sizing and CPU counters for the adaptive long-slice cap."""

from dataclasses import dataclass


def slice_tokens(remaining, cap, budget, block_size):
    """Fit one slice; only the final slice may end within a page."""
    wanted = min(remaining, cap)
    return wanted if wanted <= budget else budget // block_size * block_size


@dataclass
class AdaptivePrefillStats:
    contended_forwards: int = 0
    limited_forwards: int = 0
    limited_long_slices: int = 0
    withheld_proposal_tokens: int = 0

    def record(self, contended, limited_slices, withheld):
        """Record one submitted batch. Withheld counts changes to slice proposals.

        The comparison uses the same available token budget at each selection.
        The allocator is called only for the slice the scheduler actually takes.
        """
        if contended:
            self.contended_forwards += 1
        if limited_slices:
            self.limited_forwards += 1
            self.limited_long_slices += limited_slices
            self.withheld_proposal_tokens += withheld

    def metrics(self):
        return {
            "adaptive_contended_forwards": self.contended_forwards,
            "adaptive_limited_forwards": self.limited_forwards,
            "adaptive_limited_long_slices": self.limited_long_slices,
            "adaptive_withheld_proposal_tokens": self.withheld_proposal_tokens,
        }
