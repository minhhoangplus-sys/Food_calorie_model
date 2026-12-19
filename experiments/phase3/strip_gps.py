"""Remove GPS data from a JPEG in place without re-encoding the image.
Empties the GPS IFD (entry count -> 0, its entries and out-of-line values zeroed)."""
import struct,sys
TYPE_SIZE={1:1,2:1,3:2,4:4,5:8,6:1,7:1,8:2,9:4,10:8,11:4,12:8}
def strip(path):
    b=bytearray(open(path,'rb').read())
    assert b[:2]==b'\xff\xd8'
    i=2
    while i<len(b):
        assert b[i]==0xFF; m=b[i+1]; L=struct.unpack('>H',b[i+2:i+4])[0]
        if m==0xE1 and b[i+4:i+10]==b'Exif\x00\x00':
            t=i+10; E='<' if b[t:t+2]==b'II' else '>'
            u16=lambda o: struct.unpack(E+'H',b[t+o:t+o+2])[0]; u32=lambda o: struct.unpack(E+'I',b[t+o:t+o+4])[0]
            ifd0=u32(4); n=u16(ifd0); gps=None
            for k in range(n):
                e=ifd0+2+12*k
                if u16(e)==0x8825: gps=u32(e+8)
            if gps is None: return 'no gps'
            gn=u16(gps)
            for k in range(gn):
                e=gps+2+12*k; typ=u16(e+2); cnt=u32(e+4); size=TYPE_SIZE.get(typ,1)*cnt
                if size>4:
                    off=u32(e+8); b[t+off:t+off+size]=bytes(size)
                b[t+e:t+e+12]=bytes(12)
            b[t+gps:t+gps+2]=struct.pack(E+'H',0)
            open(path,'wb').write(b); return f'removed {gn} gps tags'
        if m==0xDA: break
        i+=2+L
    return 'no exif'
if __name__=='__main__':
    for p in sys.argv[1:]: print(p,strip(p))
