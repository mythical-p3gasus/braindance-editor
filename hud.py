"""Original HUD artwork composed with pygame; inspired by the provided reference."""
import pygame
import math

RED=(229,85,82); CYAN=(91,226,226); AMBER=(248,202,98); GREEN=(101,212,150); DIM=(121,64,78)

class HUD:
    def __init__(self): self.fonts={}; self.base=None; self.size=None
    def font(self,size,bold=False):
        key=size,bold
        if key not in self.fonts:self.fonts[key]=pygame.font.SysFont('bahnschrift,dejavusanscondensed,arial',max(10,size),bold=bold)
        return self.fonts[key]
    def draw(self,w,h,state):
        if self.size!=(w,h):
            self.size=(w,h);self.base=pygame.Surface((w,h),pygame.SRCALPHA)
            for y in range(0,h,4):pygame.draw.line(self.base,(0,0,10,23),(0,y),(w,y))
            for i in range(25):pygame.draw.rect(self.base,(7,10,27,max(2,22-i//2)),(i,i,w-2*i,h-2*i),1)
        s=self.base.copy(); scale=max(.70,min(w/1280,h/720)); p=lambda v:round(v*scale)
        def txt(text,x,y,color=RED,size=15,bold=False):s.blit(self.font(p(size),bold).render(str(text),True,color),(int(x),int(y)))
        def line(a,b,color=RED,width=1):pygame.draw.line(s,color,a,b,width)
        def panel(x,y,ww,hh):
            pygame.draw.rect(s,(13,15,32,209),(x,y,ww,hh));pygame.draw.rect(s,(141,57,73,175),(x,y,ww,hh),1)
        def wraptext(value,x,y,width,color,size=13):
            words=str(value).split(); row=''; f=self.font(p(size))
            for word in words:
                test=(row+' '+word).strip()
                if f.size(test)[0]>width and row:txt(row,x,y,color,size);y+=p(size+3);row=word
                else:row=test
            if row:txt(row,x,y,color,size)
        # Top-left identity and layer readout.
        x=p(28); y=p(29);pygame.draw.polygon(s,RED,[(x-p(13),y+p(6)),(x-p(7),y),(x-p(1),y+p(6)),(x-p(7),y+p(12))],1)
        txt('BRAINDANCE EDITOR',x,y,RED,18,True);txt('LAYER:',x,y+p(42),RED,16);txt(state['layer'],x+p(110),y+p(42),CYAN,17,True)
        for i,c in enumerate((AMBER,CYAN,(197,98,175))):
            pygame.draw.rect(s,c if i==state['layer_id'] else DIM,(x+i*p(54),y+p(72),p(45),p(4)),0 if i==state['layer_id'] else 1)
        txt('NEURAL RECONSTRUCTION // BD-19',x,y+p(86),DIM,10)
        if state['layer_id']==1 and state.get('points'):
            from depth_palette import palette_rgb, DEPTH_NEAR, DEPTH_FAR
            pal=palette_rgb(state.get('depth_colormap','turbo'))
            gx=x;gy=y+p(108);gw=p(190);gh=p(10)
            txt('DEPTH / '+state.get('depth_colormap','turbo').upper(),gx,gy,CYAN,11,True)
            for j in range(gw):
                color=tuple(map(int,pal[255-j*255//max(1,gw-1)]))
                pygame.draw.line(s,color,(gx+j,gy+p(17)),(gx+j,gy+p(17)+gh))
            unit=' m' if state.get('metric') else ' rel.'
            txt(f'NEAR {DEPTH_NEAR:g}'+unit,gx,gy+p(30),CYAN,10)
            label=f'FAR {DEPTH_FAR:g}'+unit
            txt(label,gx+gw-self.font(p(10)).size(label)[0],gy+p(30),CYAN,10)
        # Three-layer timeline, scrubbable while frozen.
        tx=int(w*.27);tw=int(w*.46);ty=p(49)
        for i,c in enumerate((AMBER,CYAN,(100,180,140))):
            yy=ty+i*p(10);line((tx,yy),(tx+tw,yy),(*c,125));pygame.draw.rect(s,(*c,170),(tx-p(15),yy-p(3),p(8),p(7)))
        cursor=int(tx+tw*state['fraction']);line((cursor,ty-p(20)),(cursor,ty+p(31)),CYAN);pygame.draw.circle(s,CYAN,(cursor,ty),p(3)); txt(state['time'],cursor-p(19),ty+p(34),AMBER,11)
        txt('LIVE' if state['live'] else 'PAUSED',tx,ty-p(23),CYAN,12,True)
        # Top right mission and camera status.
        rx=int(w*.79);txt('THE INFORMATION',rx,p(31),RED,15,True);txt('◆ '+('LIVE CAPTURE' if state['live'] else 'EXPLORE RECONSTRUCTION'),rx,p(52),AMBER,12)
        wraptext(state['camera'],rx,p(70),w-rx-p(12),GREEN,12);wraptext(state['status'] if state['live'] or state['status'].startswith('HOT SWAP') else 'PAUSED · F TO RESUME',rx,p(103),w-rx-p(12),CYAN,12);wraptext(state.get('model',''),rx,p(147),w-rx-p(12),AMBER,11)
        # Center scanner reticle.
        cx,cy=w//2,h//2; pygame.draw.circle(s,(207,94,104,160),(cx,cy),p(18),1);pygame.draw.circle(s,(207,94,104,100),(cx,cy),p(11),1)
        for a in (0,90,180,270):
            r=math.radians(a);line((cx+int(math.cos(r)*p(21)),cy+int(math.sin(r)*p(21))),(cx+int(math.cos(r)*p(28)),cy+int(math.sin(r)*p(28))),(*RED,150))
        # Data card, right middle.
        px=int(w*.72);py=int(h*.39);pw=min(p(280),w-px-p(18));ph=p(155);panel(px,py,pw,ph);txt('DATA',px+p(12),py+p(8),CYAN,14,True);line((px,py+p(28)),(px+pw,py+p(28)),DIM)
        txt('SCAN RESULTS',px+p(12),py+p(35),RED,10);txt(state['layer']+' POINT CLOUD',px+p(12),py+p(50),AMBER,15,True)
        for i,(label,value) in enumerate([('POINTS',f"{state['points']:,}"),('CAPTURE' if state.get('native') else 'INFERENCE',f"{state['ms']:.0f} ms / {state['device']}"),('DEPTH',state.get('depth_kind','RELATIVE'))]):
            yy=py+p(77+i*22);txt(label,px+p(12),yy,RED,11);txt(value,px+p(101),yy,AMBER,11)
        if state.get('slam'):
            sx=x;sy=int(h*.56);sw=min(p(350),int(w*.32));panel(sx,sy,sw,p(65))
            txt('SLAM // '+state['slam_fusion'],sx+p(10),sy+p(5),CYAN,13,True)
            wraptext(state['slam_status'] if state['live'] else 'MAP PAUSED',sx+p(10),sy+p(23),sw-p(20),AMBER,12)
            txt('J SENSOR VIEW  /  M RESET SLAM  /  P EXPORT',sx+p(10),sy+p(48),RED,10)
        # Bottom-right controls, matching reference composition.
        bx=int(w*.79);by=int(h*.66)
        for i,(key,label) in enumerate([('F','Toggle live'),('WASD','Move in 3D'),('MOUSE','Look around'),('LEFT / RIGHT','Step frame'),('Q','Mouse lock'),('T','Switch layer'),('SPACE','Playback'),('R','Reset view'),('ESC','Settings menu')]):
            yy=by+i*p(20);kw=p(77);pygame.draw.rect(s,(*CYAN,160),(bx,yy,kw,p(17)),1);txt(key,bx+p(3),yy+1,CYAN,11);txt(label,bx+kw+p(6),yy,RED,12)
        txt('MOUSE LOCKED · Q TO RELEASE' if state.get('mouse_grab') else 'MOUSE FREE · Q TO LOCK',x,h-p(94),CYAN,10)
        txt('CONNECTION ESTABLISHED' if 'CONNECTED' in state['camera'] else 'NEURAL LINK',x,int(h*.46),DIM,11);txt('◈ '+('RECORDING' if state['live'] else 'EDITOR MODE'),x,int(h*.46)+p(16),AMBER,13,True)
        txt(f"PARTICLES  //  DENSITY {state.get('particle_density',1)*100:.0f}%  //  DRIFT {state.get('particle_drift',0):.2f}",x,h-p(74),CYAN,11)
        txt('G SHAPE  /  H SPLASH  /  U DRIFT  /  B BACKGROUND  /  [ ] DENSITY  /  +/- SIZE',x,h-p(56),RED,10)
        txt('BD / LOCAL PROCESSING',x,h-p(35),RED,11);txt(f"{state['renderer']}  //  {state['fps']:.0f} FPS  //  {state['history']}/{state.get('history_capacity',30)} FRAMES  //  POINT SIZE {state['size']:.1f}",x,h-p(19),CYAN,11)
        if state['error']:
            ex=p(30);ey=int(h*.78);panel(ex,ey,int(w*.58),p(75));txt('SYSTEM NOTICE',ex+p(10),ey+p(8),AMBER,13,True);wraptext(state['error'],ex+p(10),ey+p(28),int(w*.56),AMBER,13)
        if not state['points']:
            ww=min(int(w*.68),p(660));hh=p(84);xx=(w-ww)//2;yy=int(h*.59)
            panel(xx,yy,ww,hh)
            txt(('LIVE RGB PREVIEW' if state['live'] else 'PAUSED RGB PREVIEW')+' / NO 3D DEPTH YET' if state.get('preview') else 'WAITING FOR CAMERA FRAMES',xx+p(12),yy+p(10),CYAN,18,True)
            wraptext(state['status']+' // '+state['camera'],xx+p(12),yy+p(37),ww-p(24),AMBER,13)
        if state.get('vision_enabled'):
            from scanner import project_anchor
            # World anchors are projected with the SAME camera transform as the cloud.
            # Show hollow markers; no claim of occlusion or exact object extent.
            placed=[]
            for i,anchor in enumerate(state.get('vision_anchors',())[:8]):
                pt=project_anchor(anchor.xyz,state['mvp'],w,h)
                if pt is None:continue
                xx,yy=pt
                if not (p(12)<xx<w-p(12) and p(12)<yy<h-p(12)):continue
                if any(abs(xx-a)<p(95) and abs(yy-b)<p(38) for a,b in placed):continue
                placed.append(pt);r=p(19);c=CYAN
                for dx,dy in ((-1,-1),(1,-1),(-1,1),(1,1)):
                    ax,ay=xx+dx*r,yy+dy*r
                    line((ax,ay),(ax-dx*p(8),ay),c,2);line((ax,ay),(ax,ay-dy*p(8)),c,2)
                pygame.draw.circle(s,(*c,180),(xx,yy),p(5),1)
                lx=xx+p(29);ly=yy-p(34);label=f'{anchor.label.upper()} // {anchor.score:.0%}'
                fw=max(p(116),self.font(p(12),True).size(label)[0]+p(12))
                if lx+fw>w-p(12):lx=xx-p(29)-fw
                lx=max(p(4),min(lx,w-fw-p(4)));ly=max(p(4),min(ly,h-p(36)))
                line((xx,yy),(lx if lx>xx else lx+fw,ly+p(18)),(*c,180))
                pygame.draw.polygon(s,(8,22,30,225),[(lx,ly),(lx+fw-p(7),ly),(lx+fw,ly+p(7)),(lx+fw,ly+p(32)),(lx,ly+p(32))]);line((lx,ly),(lx+fw-p(7),ly),CYAN,2)
                txt(label,lx+p(5),ly+p(2),CYAN,12,True)
                txt('SCAN LOCK / '+(f'{anchor.distance:.2f} m est.' if state.get('ai_scan') and anchor.metric else f'{anchor.distance:.2f} m' if anchor.metric else f'{anchor.distance:.2f} rel.'),lx+p(5),ly+p(17),AMBER,10)
        return s
