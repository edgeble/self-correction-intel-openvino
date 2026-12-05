"""Rename 11..16 to 1..6 once all six answer.  python finish_ids.py /dev/ttyACM0"""
import sys
import time

from scservo_sdk import PacketHandler, PortHandler

port = sys.argv[1]
ph = PortHandler(port)
pk = PacketHandler(0)
ph.openPort()
ph.setBaudRate(1000000)
ids = [sid for sid in range(0, 254) if pk.ping(ph, sid)[1] == 0]
print("before:", ids)
need = [11, 12, 13, 14, 15, 16]
if any(i not in ids for i in need):
    print("not all of 11..16 answer yet; join the missing box first")
    sys.exit(1)


def ok(r):
    return r[1] == 0


for old, new in zip(need, range(1, 7)):
    assert ok(pk.write1ByteTxRx(ph, old, 55, 0))
    time.sleep(0.05)
    assert ok(pk.write1ByteTxRx(ph, old, 5, new))
    time.sleep(0.05)
    assert ok(pk.write1ByteTxRx(ph, new, 55, 1))
    time.sleep(0.05)
    print(f"{old} -> {new}")
print("after:", [sid for sid in range(0, 254) if pk.ping(ph, sid)[1] == 0])
ph.closePort()
