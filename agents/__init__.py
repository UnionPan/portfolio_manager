"""Agent layer: tools, prompts, and the research / portfolio agents.

The agents call the `core` modules through a thin tool wrapper (`agents.tools`)
and an injectable LLM completion function, so the whole layer is unit-testable
offline without a real model or network.
"""
