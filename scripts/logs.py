"""Read the lines written by run_all.sh: 'key=value ... | key=value ...'"""
import os, re
from statistics import median

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")

def read(path):
    rows = []
    if os.path.exists(path):
        for line in open(path):
            row = dict(re.findall(r"(\w+)=(\S+)", line))
            if row: rows.append(row)
    return rows

def med(rows, value="time", **want):
    """Median of a column over all rows with the given labels, None if there are none."""
    v = [float(r[value]) for r in rows
         if value in r and all(r.get(k) == str(x) for k, x in want.items())]
    return median(v) if v else None

def values(rows, key, **want):
    """Sorted different integer values of a label."""
    return sorted({int(r[key]) for r in rows
                   if key in r and all(r.get(k) == str(x) for k, x in want.items())})
