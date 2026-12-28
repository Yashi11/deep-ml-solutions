import numpy as np
def compare_formats(values):
    """
    Simulate quantizing FP32 values to FP16, BF16, FP8_E4M3, and FP4_E2M1 formats.
    
    Args:
        values: list or numpy array of float values
    
    Returns:
        dict mapping format name to dict with keys:
            'max_representable', 'min_positive_normal', 'quantized',
            'max_abs_error', 'mean_abs_error'
    """
    values = np.asarray(values, dtype=float)
    x = np.where(np.isnan(values), 0.0, values)

    formats = {
        "fp16": (5, 10, True),
        "bf16": (8, 7, True),
        "fp8_e4m3": (4, 3, False),
        "fp4_e2m1": (2, 1, False),
    }

    results = {}
    for name, (e, m, has_inf) in formats.items():
        bias = 2**(e - 1) - 1
        min_exponent = 1 - bias
        min_normal = 2.0**min_exponent

        if has_inf:
            max_value = (
                2.0**(2**e - 2 - bias)
                * (2 - 2.0**(-m))
            )
        else:
            max_value = (
                2.0**(2**e - 1 - bias)
                * (2 - 2.0**(1 - m))
            )

        quantized = []

        for value in x:
            magnitude = abs(float(value))

            if magnitude == 0:
                rounded = 0.0

            elif magnitude > max_value:
                rounded = float("inf") if has_inf else max_value

            else:
                # frexp gives magnitude = fraction * 2**exponent.
                # Subtracting 1 gives floor(log2(magnitude)).
                exponent = int(np.frexp(magnitude)[1]) - 1

                # Below the smallest normal, use subnormal spacing.
                step = 2.0**(max(exponent, min_exponent) - m)

                # Round to nearest, ties to even.
                rounded = float(np.rint(magnitude / step) * step)

                if rounded > max_value:
                    rounded = float("inf") if has_inf else max_value

            quantized.append(float(np.copysign(rounded, value)))

        errors = [
            0.0 if q == value else abs(q - float(value))
            for q, value in zip(quantized, x)
        ]

        results[name] = {
            "max_representable": max_value,
            "min_positive_normal": min_normal,
            "quantized": quantized,
            "max_abs_error": round(max(errors, default=0.0), 6),
            "mean_abs_error": (
                round(float(np.mean(errors)), 6) if errors else 0.0
            ),
        }
    return results