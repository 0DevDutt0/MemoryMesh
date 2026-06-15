from enum import StrEnum


class MemoryType(StrEnum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    PREFERENCE = "preference"


class CompressionTier(StrEnum):
    TIER1 = "tier1"
    TIER2 = "tier2"
