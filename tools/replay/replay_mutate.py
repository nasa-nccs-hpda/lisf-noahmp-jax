"""Replay recorded Noah-MP 5.0 calls with a WRONG option, to test whether the data can tell the option from its alternative.
Usage: python replay_mutate.py <dumpdir> key=value[,key=value] [max_records start sample:N]
Example: python replay_mutate.py .../mp50v_sgp_runoff1 run=3
Same output table as replay_mp50.py; compare with the correct-option run."""
import sys
import dumpio_mp, dump50
dumpio_mp.load = dump50.load50
import replay_mp
ov = {k: int(v) for k, v in (kv.split("=") for kv in sys.argv.pop(2).split(","))}
_orig = replay_mp.options
def options(pre):
    o = _orig(pre); print("recorded options", o); o = dict(o, **ov); print("MUTATED to", ov); return o
replay_mp.options = options
replay_mp.main()
