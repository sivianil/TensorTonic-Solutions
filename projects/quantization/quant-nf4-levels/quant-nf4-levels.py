NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
       -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
       0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
       0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]


def quantize_nf4(weights: list[float], block_size: int) -> dict:
    """
    Returns one 4-bit code per weight, one absmax per block and the dequantized weights.
    """
    codes = []
    absmax, dequantized = [], []
    for block in range(0, len(weights), block_size):
        weights_block = weights[block:block+block_size]
        block_max = max(abs(w) for w in weights_block)
        absmax.append(block_max)

        for w in weights_block:
            # Get the normalized weights 
            norm_w = w / block_max if block_max > 0 else 0.0
            code = min(range(16), key=lambda i: abs(norm_w - NF4[i]))
            codes.append(code)
            dequantized.append(NF4[code] * block_max)

    return {"codes": codes, "absmax": absmax, "dequantized": dequantized}
        
        
    
