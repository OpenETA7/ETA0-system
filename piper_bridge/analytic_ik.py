"""Closed-form spherical-wrist branch enumeration for the measured Piper DH model.
No optimizer, SDK import, or hardware commands.
Subtract flange Z * 91mm to obtain the spherical wrist center. Enumerate
both shoulder signs and both planar elbow solutions; decompose the remaining
rotation as Z-Y-Z for the two wrist branches. Joint ranges here lie inside
[-pi, pi], so no extra 2*pi solutions fit the robot04 device limits.
Singular families are explicitly unsupported, never reported as infeasible.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation as R
from .kinematics import flange_transform
PI=math.pi
L=.28503; A=-.02198; D=.25075; BASE=.123; TOOL=.091

def wrap(x): return (x+PI)%(2*PI)-PI

def enumerate_ik(xyz, rotation):
 w=np.array(xyz)-TOOL*rotation[:,2]
 radius=math.hypot(w[0],w[1])
 if radius<1e-9:raise ValueError('shoulder singularity: continuous branches require separate treatment')
 rho=math.hypot(A,D);phi=math.atan2(-D,A);out=[]
 for shoulder in range(2):
  q1=wrap(math.atan2(w[1],w[0])+shoulder*PI)
  u=radius*(-1 if shoulder else 1);v=BASE-w[2]
  c=(u*u+v*v-L*L-rho*rho)/(2*L*rho)
  if abs(c)>1+1e-10:continue
  for elbow in [-1,1]:
   gamma=elbow*math.acos(np.clip(c,-1,1))
   t3=gamma-phi;t2=math.atan2(v,u)-math.atan2(rho*math.sin(gamma),L+rho*math.cos(gamma))
   q2=wrap(t2+math.radians(172.22));q3=wrap(t3+math.radians(102.78))
   r03=R.from_euler('z',q1).as_matrix()@R.from_euler('x',-PI/2).as_matrix()@R.from_euler('z',t2+t3).as_matrix()
   b=R.from_euler('x',-PI/2).as_matrix()@r03.T@rotation
   q5=math.acos(np.clip(b[2,2],-1,1))
   if abs(math.sin(q5))<1e-8:raise ValueError('wrist singularity: continuous branches require separate treatment')
   q4=math.atan2(b[1,2],b[0,2]);q6=math.atan2(b[2,1],-b[2,0])
   for wrist in [0,1]:
    q=np.array([q1,q2,q3,wrap(q4+wrist*PI),q5*(-1 if wrist else 1),wrap(q6+wrist*PI)])
    f=flange_transform(q)
    pe=np.linalg.norm(f[:3,3]-xyz)*1000;oe=math.degrees(R.from_matrix(rotation.T@f[:3,:3]).magnitude())
    assert pe<1e-6 and oe<1e-6,(q,pe,oe)
    out.append(dict(branch=[shoulder,elbow,wrist],joints_deg=np.rad2deg(q).tolist(),position_error_mm=pe,orientation_error_deg=oe))
 return out

