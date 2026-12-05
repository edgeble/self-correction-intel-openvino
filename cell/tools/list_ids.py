"""Which servo numbers answer on a board.  python list_ids.py [/dev/ttyACM0 ...]"""
import glob
import sys

from scservo_sdk import PacketHandler, PortHandler

ports = sys.argv[1:] or sorted(glob.glob("/dev/ttyACM*"))
for port in ports:
    ph = PortHandler(port)
    pk = PacketHandler(0)
    if not ph.openPort():
        print(port, "open failed")
        continue
    ph.setBaudRate(1000000)
    print(port, "IDs answering:", [sid for sid in range(0, 254) if pk.ping(ph, sid)[1] == 0])
    ph.closePort()
