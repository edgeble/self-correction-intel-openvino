# Numbering the SO-101 servos (5 Dec, found at 15:30)

The arms came assembled with every servo at number 1. Several servos answering at once as "1" garbles
nine replies in ten (COMM_RX_CORRUPT), which Studio shows as "Identify failed". With one servo alone on the
board the replies are 100 of 100 clean. So the servos are numbered 1 to 6, one plug at a time.

Scripts live on the station laptop in `~/erh/` (copies here): `list_ids.py`, `set_id.py`, `next_id.py`,
`finish_ids.py`; the step list for a person is `~/erh/NUMBERING.txt` (copy: `NUMBERING.txt`).

Order of the six motor boxes from the board up: 1 base (pan), 2 shoulder (lift), 3 elbow, 4 wrist bend,
5 wrist turn, 6 gripper. Temporary numbers 11 to 16 while joining, then `finish_ids.py` renames to 1 to 6.

Facts read from the servos: the white arm's servos report max input voltage 12.0 V (the 12 V kind), the
black arm's 8.0 V (the low-voltage kind). The kit's two adapters are 5 V 4 A: right for the leader, not for
the follower, which needs 12 V 5 A to move with force. Communication itself works at 5.4 V.
