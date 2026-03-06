"""conftest.py – make the repo root importable as a package for tests."""
import sys
import os

# Add repo root to sys.path so we can import the modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
