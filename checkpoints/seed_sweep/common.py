import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
CH=['ux','uy','theta','p']
class Blk(nn.Module):
    def __init__(s,ci,co):
        super().__init__()
        s.c1=nn.Conv2d(ci,co,3,padding=1); s.c2=nn.Conv2d(co,co,3,padding=1)
        s.n1=nn.GroupNorm(4,co); s.n2=nn.GroupNorm(4,co)
    def forward(s,x):
        return F.silu(s.n2(s.c2(F.silu(s.n1(s.c1(x))))))
class UNet(nn.Module):
    def __init__(s,ci,w):
        super().__init__()
        s.e1=Blk(ci,w); s.e2=Blk(w,2*w); s.e3=Blk(2*w,4*w); s.b=Blk(4*w,4*w)
        s.d3=Blk(4*w+4*w,2*w); s.d2=Blk(2*w+2*w,w); s.d1=Blk(w+w,w); s.o=nn.Conv2d(w,4,1)
    def forward(s,x):
        x1=s.e1(x); x2=s.e2(F.max_pool2d(x1,2)); x3=s.e3(F.max_pool2d(x2,2))
        b=s.b(F.max_pool2d(x3,2))
        y=F.interpolate(b,scale_factor=2,mode='bilinear',align_corners=False); y=s.d3(torch.cat([y,x3],1))
        y=F.interpolate(y,scale_factor=2,mode='bilinear',align_corners=False); y=s.d2(torch.cat([y,x2],1))
        y=F.interpolate(y,scale_factor=2,mode='bilinear',align_corners=False); y=s.d1(torch.cat([y,x1],1))
        return s.o(y)
