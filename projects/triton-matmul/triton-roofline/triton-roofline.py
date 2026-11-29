def roofline(flops: float, bytes_moved: float, peak_tflops: float, bandwidth_gbps: float) -> dict:
    """
    Returns intensity, ridge, attainable_tflops, bound and time_us for a kernel on a GPU.
    """
    intensity = flops / bytes_moved

    ridge = (peak_tflops  * 1e12) / (bandwidth_gbps * 1e9)

    attainable_tflops = min(peak_tflops, (intensity * bandwidth_gbps) / 1e3)

    bound = "memory" if intensity < ridge else "compute"

    time_us = (flops / (attainable_tflops * 1e12)) * 1e6

    return {
        "intensity": intensity, "ridge": ridge, "attainable_tflops": attainable_tflops, "bound": bound, "time_us": time_us
    }
    
