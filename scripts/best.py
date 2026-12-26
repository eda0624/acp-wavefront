"""best.py LOG KEY: print the value of KEY with the smallest median time."""
import sys
from logs import read, med, values
rows = read(sys.argv[1])
print(min(values(rows, sys.argv[2]), key=lambda x: med(rows, **{sys.argv[2]: x}) or 1e9))
