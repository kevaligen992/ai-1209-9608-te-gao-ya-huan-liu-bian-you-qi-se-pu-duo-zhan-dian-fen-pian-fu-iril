"""PPM gas concentration rescaling, sentinel masking, and moment stabilization."""

from hvdc_dga_fusion.dead_sensor_zero.contracts import (
    ChannelMomentState,
    NormalizedSampleFrame,
    ScaledBatchStats,
    SensorScalingError,
)
from hvdc_dga_fusion.dead_sensor_zero.service import (
    ChannelMaskNormalizer,
    combine_channel_moments,
    compute_safe_channel_stats,
)

__all__ = [
    "ChannelMaskNormalizer",
    "ChannelMomentState",
    "NormalizedSampleFrame",
    "ScaledBatchStats",
    "SensorScalingError",
    "combine_channel_moments",
    "compute_safe_channel_stats",
]
