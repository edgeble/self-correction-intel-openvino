"""With ONE servo on the board: report which ID answers and how cleanly.  python one_servo.py /dev/ttyACM0"""
import sys
from collections import Counter
from scservo_sdk import PortHandler, PacketHandler
import scservo_sdk as S
names = {getattr(S, n): n for n in dir(S) if n.startswith("COMM_")}
port = sys.argv[1]
ph = PortHandler(port); pk = PacketHandler(0); ph.openPort(); ph.setBaudRate(1000000)
ids = []
for sid in range(0, 254):
    m, res, err = pk.ping(ph, sid)
    if res == 0: ids.append(sid)
print(port, "IDs answering:", ids)
for sid in ids:
    c = Counter()
    for i in range(100):
        v, res, err = pk.read1ByteTxRx(ph, sid, 62); c[names.get(res, res)] += 1
    print("  id", sid, dict(c))
ph.closePort()
