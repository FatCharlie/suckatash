"""suckatash: a matrix-native, ring-free, leveled homomorphic encryption prototype.

NOT SECURE FOR REAL USE. Research toy; see README.
"""

from .modmat import modmatmul
from .linear import LinearHE
from .gsw import GSW

__all__ = ["modmatmul", "LinearHE", "GSW"]
__version__ = "0.1.0"
