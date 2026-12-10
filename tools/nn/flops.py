"""Prints conv GFLOPs per forward for each model at the shapes the pipeline uses.
Usage: python flops.py <dir containing <name>_model/config.json>"""
import sys, os
import json
def flops(cfg, H, W, B):
    mc=cfg['model_channels']; mults=cfg['model_channel_mults']; nb=cfg['layers_per_block']; nb=[nb]*len(mults) if isinstance(nb,int) else nb
    inc=cfg['in_channels']; outc=cfg['out_channels'] or inc
    F=0; cout=inc+1; skips=[]
    def conv(ci,co,k,h,w): return 2*ci*co*k*k*h*w
    for l,m in enumerate(mults):
        ch=mc*m; h,w=H>>l,W>>l
        if l==0: F+=conv(cout,ch,3,h,w); cout=ch; skips.append(cout)
        else: F+=2*conv(cout,cout,3,h,w); skips.append(cout)
        for i in range(nb[l]):
            ci=cout; cout=ch; F+=conv(cout,cout,3,h,w)*2 + (conv(ci,cout,1,h,w) if ci!=cout else 0); skips.append(cout)
    for l in reversed(range(len(mults))):
        ch=mc*mults[l]; h,w=H>>l,W>>l
        if l==len(mults)-1: F+=4*conv(cout,cout,3,h,w)
        else: F+=2*conv(cout,cout,3,h,w)
        for i in range(nb[l]+1):
            ci=cout+skips.pop(); cout=ch; F+=conv(ci,cout,3,h,w)+conv(cout,cout,3,h,w)+(conv(ci,cout,1,h,w) if ci!=cout else 0)
    F+=conv(cout,outc,3,H,W)
    return F*B
for n,H,B in [('coarse',64,1),('base',64,3),('decoder',256,1)]:
    cfg=json.load(open(os.path.join(sys.argv[1], '%s_model/config.json'%n)))
    print(n, '%.1f GFLOP'%(flops(cfg,H,H,B)/1e9))
