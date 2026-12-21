"""FasterOmni video question-answering inference pipeline."""
from .backends import GenerationOutput, ModelBackend, PreparedModelInputs, list_backends, register_backend, resolve_backend
from .pipeline import SparseInferencePipeline as FasterOmniPipeline

__version__ = "1.0.0"
__all__ = ["FasterOmniPipeline", "ModelBackend", "PreparedModelInputs", "GenerationOutput",
           "register_backend", "resolve_backend", "list_backends", "__version__"]
