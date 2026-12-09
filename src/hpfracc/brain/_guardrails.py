"""Private non-clinical guardrail and dtype helpers for hp.brain and hp.observe."""

from __future__ import annotations

from typing import Any

from hpfracc._backend import validate_real_numeric_dtype

NON_CLINICAL_DISCLAIMER = (
    "Experimental research-software model output only. Not biological, clinical, "
    "diagnostic, or subject-specific evidence; ground truth and criticality "
    "signatures are strictly model- and measurement-relative."
)


def _resolve_float_dtype(dtype: Any, *, jnp: Any, msg: str) -> Any:
    """Resolve explicit or default ``float32`` dtype without silent X64 promotion."""

    if dtype is None:
        return jnp.float32
    resolved = jnp.dtype(dtype)
    validate_real_numeric_dtype(resolved, message=msg)
    return jnp.result_type(resolved, float)
