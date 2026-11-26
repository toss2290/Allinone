"""Small shared helper for the Poly Source header/mesh-check features."""

import bpy

# This package's own module name, so preferences can be looked up the same
# way regardless of whether Blender loaded it as a legacy add-on or extension.
_addon_package = __package__


def get_addon_prefs():
    """Safely return this add-on's AddonPreferences, or None."""
    try:
        return bpy.context.preferences.addons[_addon_package].preferences
    except Exception:
        return None
