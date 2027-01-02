"""MatrixFlow FP4 node kernels.

These operations use MatrixFlow's 4-bit node domain (unsigned values 0..15),
not IEEE FP4 floating-point formats. Addition wraps modulo 16; matrix
accumulation widens to signed Python integers.
"""
def _nibble(value):
    if isinstance(value,bool) or not isinstance(value,int) or not 0<=value<=15:
        raise ValueError("FP4 node values must be integers in [0, 15]")
    return value
def pack_nibbles(values):
    values=[_nibble(v) for v in values]
    out=bytearray((len(values)+1)//2)
    for i,value in enumerate(values):
        if i&1: out[i//2]|=value<<4
        else: out[i//2]=value
    return bytes(out)
def unpack_nibbles(data,count):
    if count<0 or count>len(data)*2 or len(data)!=(count+1)//2:
        raise ValueError("packed byte length does not match requested element count")
    return [(data[i//2]>>4)&15 if i&1 else data[i//2]&15 for i in range(count)]
def add_packed(left,right,count):
    a=unpack_nibbles(left,count); b=unpack_nibbles(right,count)
    return pack_nibbles([(x+y)&15 for x,y in zip(a,b)])
def matmul(a,b,tile=16):
    if not a or not b or not 1<=tile<=128: raise ValueError("non-empty matrices and tile 1..128 required")
    rows=len(a); inner=len(a[0]); cols=len(b[0])
    if inner!=len(b) or any(len(row)!=inner for row in a) or any(len(row)!=cols for row in b):
        raise ValueError("incompatible or ragged matrix dimensions")
    if rows>256 or cols>256 or inner>256: raise ValueError("matrix dimensions exceed 256")
    for row in a:
        for value in row: _nibble(value)
    for row in b:
        for value in row: _nibble(value)
    out=[[0]*cols for _ in range(rows)]
    for ii in range(0,rows,tile):
        for kk in range(0,inner,tile):
            for jj in range(0,cols,tile):
                for i in range(ii,min(ii+tile,rows)):
                    for k in range(kk,min(kk+tile,inner)):
                        av=a[i][k]
                        for j in range(jj,min(jj+tile,cols)): out[i][j]+=av*b[k][j]
    return out
