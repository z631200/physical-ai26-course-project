"""Separate local window. Only accept keys while this window has focus."""
import sys, socket, os, signal, time
import pygame as pg
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
signal.signal(signal.SIGINT,signal.SIG_IGN)
pipe=socket.socket(fileno=int(sys.argv[1]))
pipe.setblocking(False)
manual=sys.argv[2]!='auto'
views=len(sys.argv)>3 and sys.argv[3]=='views'
pg.display.init()
pg.display.set_caption('Cup Stacking | '+sys.argv[2])
screen=pg.display.set_mode((1024,720) if views else (1152,594),pg.RESIZABLE)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
lg,sm=[ImageFont.truetype(font,n,index=3) for n in (26,20)]
clock=pg.time.Clock()
frame=Image.new('RGB',(1280,480),'#183447')
status='正在載入 Isaac Sim，請稍候…'
last=None
def notify(s):
    try: pipe.send(s.encode())
    except (BrokenPipeError,ConnectionResetError): sys.exit()
while True:
    for event in pg.event.get():
        if event.type==pg.QUIT or (event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE):
            notify('exit')
            sys.exit()
        if manual and event.type==pg.WINDOWFOCUSLOST: notify('pause')
        if manual and event.type in (pg.KEYDOWN,pg.KEYUP):
            key=pg.key.name(event.key).upper()
            if len(key)==1 and key in 'BRNWSADJKCMEQHLIU':
                notify(('+' if event.type==pg.KEYDOWN else '-')+key)
        if event.type==pg.VIDEORESIZE: last=None
    try:
        while True:
            data=pipe.recv(240000)
            if not data: sys.exit()
            if data.startswith(b'\xff\xd8'):
                frame=Image.open(BytesIO(data)).convert('RGB')
                last=None
            else: status=data.decode()
    except BlockingIOError: pass
    except ConnectionResetError: break
    if last!=status:
        fw,fh=frame.size
        W=max(1280,fw); base=60+fh
        out=Image.new('RGB',(W,base+120),'#0d2030')
        out.paste(frame,((W-fw)//2,60))
        pen=ImageDraw.Draw(out)
        pen.text((18,10),status,font=lg,fill='#83f5db')
        if fh>500:  # 2x2 grid: recorded front / wrist on top, preview-only views below
            x0=(W-fw)//2
            for (x,y),name in zip(((0,0),(480,0),(0,360),(480,360)),('前方相機（錄製）','腕部相機（錄製）','側視（僅觀察）','基座視角（僅觀察）')):
                pen.rectangle((x0+x+6,60+y+6,x0+x+190,60+y+34),fill='#0d2030')
                pen.text((x0+x+12,60+y+8),name,font=sm,fill='white')
        else:
            pen.text((18,549),'前方相機',font=sm,fill='white')
            pen.text((658,549),'腕部相機',font=sm,fill='white')
        pen.text((W-210,base+9),'Esc  結束',font=sm,fill='#bde0f0')
        if manual:
            lines=['B  開始／繼續      W / S  前後      A / D  左右      J / K  上下      M  夾緊      C  張開',
                   'R  捨棄重來      N  確認成功並存檔      切換視窗會暫停，請先點選本視窗再按 B']
        else: lines=['狀態機自動控制     /     每回合結束時檢查成功條件，僅保存通過的回合',
                     '只錄製前方與腕部相機；側視與基座視角僅供觀察，不寫入資料集。' if views else '雙鏡頭預覽與訓練資料分開，畫面文字不會寫入資料集。']
        for i,t in enumerate(lines): pen.text((18,base+44+34*i),t,font=sm,fill='#e6edf5')
        surf=pg.image.fromstring(out.tobytes(),out.size,'RGB')
        rect=surf.get_rect().fit(screen.get_rect())
        screen.fill((0,0,0)); screen.blit(pg.transform.scale(surf,rect.size),rect)
        pg.display.flip()
        last=status
    clock.tick(30)
