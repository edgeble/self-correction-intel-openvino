import glob, sys
from scservo_sdk import PortHandler, PacketHandler
ports = sys.argv[1:] or sorted(glob.glob("/dev/ttyACM*"))
for port in ports:
    ph = PortHandler(port); pk = PacketHandler(0)
    if not ph.openPort(): print(port, "open failed"); continue
    ph.setBaudRate(1000000); found = []
    for sid in range(0, 31):
        model, res, err = pk.ping(ph, sid)
        if res == 0: found.append(sid)
    ph.closePort(); print(port, "servos answering:", found if found else "NONE")
