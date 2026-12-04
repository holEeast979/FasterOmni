"""FasterOmni video question-answering inference pipeline."""
from .pipeline import SparseInferencePipeline as FasterOmniPipeline

__version__ = "1.0.0"
__all__ = ["FasterOmniPipeline", "__version__"]
