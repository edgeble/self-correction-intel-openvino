"""Give the newly plugged servo (still number 1) the number <new>.  python next_id.py /dev/ttyACM1 13"""
import sys, time
from scservo_sdk import PortHandler, PacketHandler
port, new = sys.argv[1], int(sys.argv[2])
ph = PortHandler(port); pk = PacketHandler(0); ph.openPort(); ph.setBaudRate(1000000)
ids = [sid for sid in range(0, 254) if pk.ping(ph, sid)[1] == 0]
print("before:", ids)
if 1 not in ids:
    print("no servo answers as 1: is the new one plugged in? (or two new ones at once: unplug one)"); ph.closePort(); sys.exit(1)
ok = lambda r: r[1] == 0
assert ok(pk.write1ByteTxRx(ph, 1, 55, 0)); time.sleep(0.05)
assert ok(pk.write1ByteTxRx(ph, 1, 5, new)); time.sleep(0.05)
assert ok(pk.write1ByteTxRx(ph, new, 55, 1)); time.sleep(0.05)
print("after:", [sid for sid in range(0, 254) if pk.ping(ph, sid)[1] == 0])
ph.closePort()
