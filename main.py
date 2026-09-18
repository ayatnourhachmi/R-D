#!/usr/bin/env python3
"""ZerFew-GraphTransfer CLI.

Training-free zero-shot BP on a text-attributed citation graph, with optional
budgeted LLM bundle refinement (≤10 calls). API keys are read from the
OPENROUTER_API_KEY environment variable only.
"""

from zerfew.__main__ import main

if __name__ == "__main__":
    main()
