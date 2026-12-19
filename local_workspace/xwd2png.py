"""Convert an X11 xwd dump to PNG/JPEG (optionally downscaled). usage: xwd2png.py in.xwd out.{png,jpg} [max_width]"""
import struct, sys
from PIL import Image
d = open(sys.argv[1], 'rb').read()
h = struct.unpack('>25I', d[:100])
hsize, ver, fmt, depth, w, ht = h[0], h[1], h[2], h[3], h[4], h[5]
bpl, bpp, ncolors = h[12], h[11], h[19]
off = hsize + ncolors * 12
byte_order = h[7]
raw = d[off:off + bpl * ht]
mode = ('BGRX' if byte_order == 0 else 'XRGB') if bpp == 32 else ('BGR' if byte_order == 0 else 'RGB')
im = Image.frombuffer('RGBX' if bpp == 32 else 'RGB', (w, ht), raw, 'raw', mode, bpl, 1).convert('RGB')
if len(sys.argv) > 3 and w > int(sys.argv[3]):
    W = int(sys.argv[3]); im = im.resize((W, round(ht * W / w)), Image.LANCZOS)
im.save(sys.argv[2], quality=85) if sys.argv[2].endswith('.jpg') else im.save(sys.argv[2])
