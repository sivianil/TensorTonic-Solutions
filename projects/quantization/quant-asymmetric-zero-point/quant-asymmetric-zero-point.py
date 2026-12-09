import numpy as np
def quantize_asymmetric(values: list[float], bits: int) -> dict:
    """
    Returns the integer codes, the scale, the zero point and the dequantized values.
    """
    quantized_values = []
    dequantized_values = []
    small = np.min(values)
    large = np.max(values)
    lo = min(small, 0.0)
    hi = max(large, 0.0)
    top = 2 ** bits - 1
    scale = 1.0 if hi == lo else (hi - lo) / top 
    zero_point = np.round(-lo / scale).astype(int)

    for value in values:
        q = np.round(value / scale).astype(int) + zero_point
        quantized_values.append(min(max(q, 0), top))
        
        dequantized = (q - zero_point) * scale 

        dequantized_values.append(dequantized)

    return {
        "q": quantized_values, 
        "scale": scale, 
        "zero_point": zero_point,
        "dequantized": dequantized_values
    }
