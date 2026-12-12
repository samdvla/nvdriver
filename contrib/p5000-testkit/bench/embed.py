#!/usr/bin/env python3
"""embed.py <name> <in-file> <out-header> [text]: writes a C array (binary) or NUL-terminated string (text)."""
import sys

name, src, dst = sys.argv[1:4]
text = len(sys.argv) > 4 and sys.argv[4] == "text"
data = open(src, "rb").read()
if text:
    data += b"\0"
with open(dst, "w") as f:
    f.write("/* generated from %s */\n" % src.split("/")[-1])
    f.write("static const unsigned char %s[%d] __attribute__((aligned(8))) = {\n" % (name, len(data)))
    for i in range(0, len(data), 16):
        f.write("  " + ", ".join("0x%02x" % b for b in data[i:i + 16]) + ",\n")
    f.write("};\n")
