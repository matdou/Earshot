"""US civil registration (N-number) from an ICAO 24-bit address in the US block (a00001-adf7c7).

The FAA assigns US addresses in a fixed order over the N-number space, so the mapping is computed, not looked up.
Returns None outside the US block. Reference values: a00001 = N1, adf7c7 = N99999.
"""
CHARSET = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # letters used in N-numbers (no I, O)
DIGITSET = "0123456789"
SUFFIX_SIZE = 1 + len(CHARSET) * (1 + len(CHARSET))  # 601: none, one letter, two letters
BUCKET4 = 1 + len(CHARSET) + len(DIGITSET)  # 35
BUCKET3 = len(DIGITSET) * BUCKET4 + SUFFIX_SIZE  # 951
BUCKET2 = len(DIGITSET) * BUCKET3 + SUFFIX_SIZE  # 10111
BUCKET1 = len(DIGITSET) * BUCKET2 + SUFFIX_SIZE  # 101711


def _suffix(offset):
    """Letter suffix for an offset 0..600 (0 = none)."""
    if offset == 0:
        return ""
    i = (offset - 1) // (len(CHARSET) + 1)
    s = CHARSET[i]
    rem = (offset - 1) % (len(CHARSET) + 1)
    return s + (CHARSET[rem - 1] if rem else "")


def n_number(hex_code):
    try:
        v = int(str(hex_code).strip().lower(), 16)
    except ValueError:
        return None
    if not 0xA00001 <= v <= 0xADF7C7:
        return None
    off = v - 0xA00001
    out = "N" + str(off // BUCKET1 + 1)
    off %= BUCKET1
    if off < SUFFIX_SIZE:
        return out + _suffix(off)
    off -= SUFFIX_SIZE
    out += str(off // BUCKET2)
    off %= BUCKET2
    if off < SUFFIX_SIZE:
        return out + _suffix(off)
    off -= SUFFIX_SIZE
    out += str(off // BUCKET3)
    off %= BUCKET3
    if off < SUFFIX_SIZE:
        return out + _suffix(off)
    off -= SUFFIX_SIZE
    out += str(off // BUCKET4)
    off %= BUCKET4
    if off == 0:
        return out
    if off <= len(CHARSET):
        return out + CHARSET[off - 1]
    return out + DIGITSET[off - 1 - len(CHARSET)]
