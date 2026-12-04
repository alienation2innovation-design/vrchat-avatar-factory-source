import struct

from tools.runtime_probe import osc_listen as O


def _msg(addr, tag, payload):
    def pad(b):
        return b + b"\0" * (4 - len(b) % 4)
    return pad(addr.encode()) + pad(("," + tag).encode()) + payload


def test_float_int_bool_and_bundle():
    f = _msg("/avatar/parameters/AFC_Knee_L", "f", struct.pack(">f", 0.5))
    i = _msg("/avatar/parameters/Viseme", "i", struct.pack(">i", 10))
    b = _msg("/avatar/parameters/Toggle_sash", "T", b"")
    assert O.parse(f) == [("/avatar/parameters/AFC_Knee_L", 0.5)]
    assert O.parse(i) == [("/avatar/parameters/Viseme", 10)]
    assert O.parse(b) == [("/avatar/parameters/Toggle_sash", True)]
    bundle = b"#bundle\0" + b"\0" * 8 + struct.pack(">i", len(f)) + f + struct.pack(">i", len(i)) + i
    assert O.parse(bundle) == [("/avatar/parameters/AFC_Knee_L", 0.5), ("/avatar/parameters/Viseme", 10)]
