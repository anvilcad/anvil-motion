"""The wearer: a parametric human body the suit is fitted on and tested with (CR-motion-4).

This subpackage imports nothing else from anvil_motion, so it can move to its own repository when a
second consumer needs it.
"""

from .body import BodyDef, build
from .profile import Profile, ProfileError, load, presets

__all__ = ["BodyDef", "Profile", "ProfileError", "build", "load", "presets"]
