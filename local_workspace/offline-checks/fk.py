import numpy as np
# Franka Panda modified DH (Craig): a, d, alpha per joint, then flange d=0.107
DH=[(0,0.333,0),(0,0,-np.pi/2),(0,0.316,np.pi/2),(0.0825,0,np.pi/2),(-0.0825,0.384,-np.pi/2),(0,0,np.pi/2),(0.088,0,np.pi/2)]
def _T(a,d,al,th):
    ca,sa,ct,st=np.cos(al),np.sin(al),np.cos(th),np.sin(th)
    return np.array([[ct,-st,0,a],[st*ca,ct*ca,-sa,-d*sa],[st*sa,ct*sa,ca,d*ca],[0,0,0,1]])
def hand_base(q):
    T=np.eye(4)
    for (a,d,al),th in zip(DH,q[:7]): T=T@_T(a,d,al,th)
    T=T@_T(0,0.107,0,0)
    return T[:3,3]
def hand_world(q):
    p=hand_base(q)
    return np.array([9.0-p[1],6.0+p[0],0.9+p[2]])
