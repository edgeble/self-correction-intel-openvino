"""With ONE servo on the board: give it a new ID.  python set_id.py /dev/ttyACM0 <current_id> <new_id>"""
import sys, time
from scservo_sdk import PortHandler, PacketHandler
port, cur, new = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ph = PortHandler(port); pk = PacketHandler(0); ph.openPort(); ph.setBaudRate(1000000)
ok = lambda r: r[1] == 0
assert ok(pk.ping(ph, cur)), f"id {cur} does not answer"
assert ok(pk.write1ByteTxRx(ph, cur, 55, 0)), "unlock failed"      # EEPROM lock off
time.sleep(0.05)
assert ok(pk.write1ByteTxRx(ph, cur, 5, new)), "write ID failed"    # ID register
time.sleep(0.05)
assert ok(pk.write1ByteTxRx(ph, new, 55, 1)), "lock failed"         # EEPROM lock on
time.sleep(0.05)
print("servo now answers as", new, ":", ok(pk.ping(ph, new)), "; old id answers:", ok(pk.ping(ph, cur)))
ph.closePort()
