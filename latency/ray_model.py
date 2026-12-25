"""Theoretical optics only: NOT experimentally measured event timestamps."""
import math
SPEED_OF_LIGHT_MPS = 299_792_458


def estimated_ray_times(range_m):
    """Return geometric one-way / round-trip travel-time estimates (nanoseconds)."""
    if not math.isfinite(range_m) or range_m<0:
        raise ValueError('Range must be finite and nonnegative')
    one_way_ns=range_m/SPEED_OF_LIGHT_MPS*1e9
    return {'outbound_estimated_ns':one_way_ns,
            'inbound_estimated_ns':one_way_ns,
            'roundtrip_estimated_ns':2*one_way_ns,
            'provenance':'theoretical 2*d/c; no physical Gazebo lidar emission/hit/return timestamps'}
