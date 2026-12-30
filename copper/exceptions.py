"""
exceptions.py
====================================
This module contains the exceptions specific to Copper.
"""


class InsufficientCapacityError(ValueError):
    """Raised when equipment cannot meet the load at one of its rating conditions."""
