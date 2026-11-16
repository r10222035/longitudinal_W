"""Core event selection logic."""

try:
    from .cuts import (
        CUT_STAGE,
        pass_SR_cuts,
        pass_low_mjj_cr_cuts,
        pass_WZ_CR_cuts,
    )
    from .parallel import selection_cut_parallel, selection_cut_with_region
except ImportError:
    CUT_STAGE = {}
    pass_SR_cuts = None
    pass_low_mjj_cr_cuts = None
    pass_WZ_CR_cuts = None
    selection_cut_parallel = None
    selection_cut_with_region = None

__all__ = [
    "CUT_STAGE",
    "pass_SR_cuts",
    "pass_low_mjj_cr_cuts",
    "pass_WZ_CR_cuts",
    "selection_cut_parallel",
    "selection_cut_with_region",
]
