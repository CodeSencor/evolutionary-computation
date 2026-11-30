"""Converts a list of node ids (typed or pasted into the console) into x;y;cost lines.

Usage:
    python node_ids.py TSPB.csv
    Ids: 72, 193, 194, 20, 74, 9

Instance file: x;y;cost per line (id = line number, counted from 0).
If the file name is not given as an argument, the script asks for it.
The list may use commas or spaces as separators.
"""
import re
import sys


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else input("Instance file: ").strip()
    with open(path) as f:
        nodes = [line.strip() for line in f if line.strip()]

    text = input("Ids: ")

    for tok in re.split(r"[,\s]+", text.strip()):
        if not tok:
            continue
        i = int(tok)
        if not 0 <= i < len(nodes):
            sys.exit(f"id {i} is out of range (instance has {len(nodes)} nodes)")
        print(nodes[i])


if __name__ == "__main__":
    main()