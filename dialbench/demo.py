"""Synthetic photographs of a bench analog dial, with native support images."""
from datetime import datetime,timedelta,timezone

import numpy as np

from .frame import Frame, Scene


TRAINING_SOURCE="dialbench-native-dial-g3-v1"
TRAINING_LABEL="G-3 · Synthetic analog dial"
WIDTH,HEIGHT=466,288
HUB=(232,153)
TIPS=((143,93),(296,74))


def render_dial(index):
    y,x=np.indices((HEIGHT,WIDTH))
    dx,dy=x-HUB[0],y-HUB[1]
    radius=np.hypot(dx,dy)
    angle=np.degrees(np.arctan2(dy,dx))%360
    picture=np.zeros((HEIGHT,WIDTH),dtype=float)+104
    picture[radius<=117]=228
    picture[(radius>113)&(radius<=117)]=82
    picture[(radius>116)&(radius<=121)]=53
    for heading in range(195,347,10):
        deviation=abs((angle-heading+180)%360-180)
        major=(heading-195)%20==0
        mark=((radius>=90) & (radius<=101) & (deviation<(.65 if major else .48)))
        picture[mark]=64
        outer=((radius>=104) & (radius<=110) & (deviation<(.66 if major else .52)))
        if major or heading in (225,265,305,345):
            picture[outer]=69
    pointer=(np.array(TIPS)-HUB).astype(float)
    for i,(tx,ty) in enumerate(pointer):
        norm=np.hypot(tx,ty)
        tangent=(dx*tx+dy*ty)/norm
        normal=(dx*ty-dy*tx)/norm
        shaft=(tangent>=0)&(tangent<=norm-(1 if i==0 and index in (1,3) else 0))&(abs(normal)<(2.3 if i==0 else 1.4))
        picture[shaft]=84 if i==0 else 126
    picture[radius<=8]=67
    picture[radius<3]=99
    glare=(dy+76+dx*.29>0)&(dy+72+dx*.29<0)&(radius<111)
    picture[glare]+=9
    picture+=np.random.default_rng(329+index).normal(0,1.1,size=picture.shape)
    channels=np.stack([picture*1.01,picture,picture*.975],axis=-1)
    return np.rint(np.clip(channels,0,255)).astype(np.uint8)


def survey_frames():
    at=datetime(2026,11,28,4,12,tzinfo=timezone.utc)
    names=("G-3 · Original dial","G-3 · Dial repeat","G-3 · Face reference","G-3 · Second dial repeat")
    captures=[]
    for index,name in enumerate(names):
        native=np.ones((HEIGHT,WIDTH),dtype=bool)
        if index in (1,3):
            native[63:67,295:299]=False
        metadata=Scene.read({
            "name":name,"captured_at":(at+timedelta(minutes=7*index)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"Synthetic analog dial panel",
            "specimen_kind":"dial-face" if index==0 else "dial-repeat",
            "specimen_part":"dial-window","mm_per_pixel":.02,
            "notes":"Procedural original needle and graduation photo fixture.",
        },synthetic=True)
        captures.append(Frame(render_dial(index),native,metadata))
    return captures
