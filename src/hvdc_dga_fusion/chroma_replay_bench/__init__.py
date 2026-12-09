"""Five-way parity verifier, adversarial fault replay, and linear benchmark probe."""

from hvdc_dga_fusion.chroma_replay_bench.contracts import (
    BenchProbeReport,
    FaultReplayReport,
    ParityCheckReport,
)
from hvdc_dga_fusion.chroma_replay_bench.service import (
    ChromaReplayVerifier,
    generate_synthetic_station_stream,
)

__all__ = [
    "BenchProbeReport",
    "ChromaReplayVerifier",
    "FaultReplayReport",
    "ParityCheckReport",
    "generate_synthetic_station_stream",
]
