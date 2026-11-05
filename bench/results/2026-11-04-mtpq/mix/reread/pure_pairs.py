#!/usr/bin/env python3
"""Re-read Window XXS's teacher-forced logpos files for the same-model pairs only:
xxs -> iq2xs (Swift-abl, quant step), rco -> xxs (Swift IQ3_XXS, abliteration only), and live -> live_ctl (floor).
usage: pure_pairs.py READER.py AB_DIR REQUESTS.json"""
import importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("rd", sys.argv[1]); rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)
rd.PAIRS = (("xxs", "iq2xs"), ("rco", "xxs"), ("rco", "iq2xs"), ("live", "live_ctl"))
bad, notes = [], []
rd.quality(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), bad, notes)
for n in notes: print("NOTE:", n)
for b in bad: print("BAD:", b)
