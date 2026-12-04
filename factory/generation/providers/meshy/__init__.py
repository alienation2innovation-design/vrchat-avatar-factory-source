"""The hosted, paid generation provider — the only package that names it.

Everything vendor-specific in the Avatar Factory stops at this package
boundary: the endpoints, the field names, the model ids, the error
vocabulary, the licence. The rest of the factory addresses this
generator by the string ``"meshy"`` and sees nothing else — which is
what ``tests/unit/generation/test_neutrality.py`` enforces, and what
makes swapping the stack one changed string in a caller.

The package registers itself on import, in the shape the registry
documents: the registry finds it by directory name and imports it only
when somebody asks for it by name. Import is cheap — stdlib only, no
third-party dependency, no network, no side effect beyond the
registration.

**Importing this package cannot spend money.** Nothing here opens a
socket at import time; the one function that opens one calls
``netguard.assert_egress_allowed`` on the line before it.
"""

from __future__ import annotations

from factory.generation import registry

from .endpoints import (
    API_BASE_URL,
    API_HOST,
    DOCS_VERSION,
    Endpoint,
    MODEL_MESHY_7,
)
from .policies import LIVE1_POLICY_ID, POLICIES
from .provider import PROVIDER_NAME, PROVIDER_VERSION, MeshyProvider

registry.register(PROVIDER_NAME, MeshyProvider, replace=True)

__all__ = [
    "PROVIDER_NAME", "PROVIDER_VERSION", "MeshyProvider",
    "API_HOST", "API_BASE_URL", "DOCS_VERSION", "MODEL_MESHY_7",
    "Endpoint", "POLICIES", "LIVE1_POLICY_ID",
]
