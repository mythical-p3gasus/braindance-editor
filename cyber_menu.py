"""Cyberpunk-inspired, native Pygame menu. All actions use SettingsMenu's controller."""
from pathlib import Path

RED=(247,69,81); RED_DIM=(117,44,55); CYAN=(103,239,234)
WHITE=(213,234,237); MUTED=(139,166,174); AMBER=(246,199,106)
TABS=(('01','INPUT','Capture'),('02','DEPTH AI','Neural processing'),('03','RENDER','Particle systems'),('04','MAPPING','Spatial reconstruction'))
HEADINGS=('CAPTURE INTERFACE','NEURAL DEPTH ENGINE','VISUAL RECONSTRUCTION','SPATIAL MAPPING')
HINTS=('Webcam, video, Kinect or stereo. F = live/pause; Left/Right = replay; Q = mouse lock.',
       'Hot Swap loads the selected model. SSDLite labels objects in the point cloud.',
       'Particle shape and palettes update live. Replay defaults to 30 frames.',
       'SLAM supports all camera sources and video. Reset SLAM clears the map and replay (M).')
SLIDERS={'point_size','particle_density','particle_drift','splash_duration','depth_smoothing'}
NAMES={'auto':'Automatic','cpu':'CPU','strict':'OpenGL','cuda':'GPU','mps':'Apple MPS',
       'webcam':'Webcam','video':'Video','kinect':'Kinect v1','stereo':'Calibrated stereo','demo':'Synthetic demo',
       'gather':'Circular','gather-square':'Square','visual':'RGB','depth':'Depth','thermal':'Simulated thermal',
       'turbo':'Turbo','viridis':'Viridis','inferno':'Inferno','plasma':'Plasma','grayscale':'Grayscale','cyan':'Cyan',
       'voxel':'Voxel fusion','tsdf':'TSDF'}

def format_value(key,value):
    if isinstance(value,bool):return 'ON' if value else 'OFF'
    if isinstance(value,tuple):return f'{value[0]} × {value[1]}'
    if key=='renderer' and value=='auto':return 'Automatic'
    if key=='particle_density' or key in ('particle_drift','depth_smoothing','vision_confidence'):return f'{value*100:.0f}%'
    if key=='point_size':return f'{value:.1f} px'
    if key=='splash_duration':return f'{value:g} s'
    if isinstance(value,str):return NAMES.get(value,value)
    return f'{value:g}'

def draw_menu(menu,surface,visual,hud):
    import pygame as pg
    w,h=surface.get_size(); menu.hit=[]
    # Design in a 1280x720 safe area. Use the same transform for art and hitboxes.
    k=.8*min(w/1280,h/720); ox=(w-1280*k)/2; oy=(h-720*k)/2
    def xy(x,y):return (round(ox+x*k),round(oy+y*k))
    def rect(x,y,ww,hh):
        a,b=xy(x,y);c,d=xy(x+ww,y+hh);return pg.Rect(a,b,max(1,c-a),max(1,d-b))
    def line(x,y,xx,yy,color=RED_DIM,width=1):pg.draw.line(surface,color,xy(x,y),xy(xx,yy),max(1,round(width*k)))
    def box(x,y,ww,hh,color,width=0):pg.draw.rect(surface,color,rect(x,y,ww,hh),max(1,round(width*k)) if width else 0)
    def poly(points,color,width=0):pg.draw.polygon(surface,color,[xy(*pt) for pt in points],max(1,round(width*k)) if width else 0)
    def plate(x,y,ww,hh,fill,stroke,cut=10):
        pts=[(x,y),(x+ww-cut,y),(x+ww,y+cut),(x+ww,y+hh),(x+cut,y+hh),(x,y+hh-cut)]
        poly(pts,fill);poly(pts,stroke,1)
    def text(value,x,y,color=WHITE,size=16,bold=False,limit=None,align='left'):
        f=hud.font(max(10,round(size*k)),bold);v=str(value)
        if limit is not None:
            allowed=max(0,round(limit*k))
            if f.size(v)[0]>allowed:
                while v and f.size(v+'…')[0]>allowed:v=v[:-1]
                v=v+'…' if v else ''
        img=f.render(v,True,color); xx,yy=xy(x,y)
        if align=='right':xx-=img.get_width()
        elif align=='center':xx-=img.get_width()//2
        surface.blit(img,(xx,yy))
    mouse=pg.mouse.get_pos()
    def button(x,y,ww,hh,label,action,data=None,selected=False,primary=False):
        r=rect(x,y,ww,hh);hot=r.collidepoint(mouse)
        accent=CYAN if selected or hot else RED
        fill=(20,60,66) if selected or hot else (32,15,25)
        if primary:accent=CYAN if hot else RED;fill=CYAN if hot else RED
        plate(x,y,ww,hh,fill,accent,7)
        text(label,x+ww/2,y+(hh-18)/2,(9,17,22) if primary else accent,15,True,ww-12,'center')
        menu.hit.append((r,action,data))
    # Dark translucent overlay retains the point cloud behind the menu.
    shade=pg.Surface((w,h),pg.SRCALPHA);shade.fill((4,7,14,145));surface.blit(shade,(0,0));box(20,12,1240,696,(7,12,20))
    # Scanlines, asymmetric border and small technical details.
    for yy in range(12,708,6):line(20,yy,1260,yy,(11,16,24))
    line(26,19,1254,19,RED);line(26,19,26,70,RED,2);line(1254,19,1254,70,RED,2)
    line(26,700,1254,700,RED_DIM);line(26,650,26,700,RED);line(1254,650,1254,700,RED)
    for i in range(9):poly([(1010+i*12,25),(1017+i*12,25),(1010+i*12,33),(1003+i*12,33)],RED_DIM)
    text('BD / 19',40,28,RED,12,True);text('NEURAL INTERFACE  //  LOCAL SESSION',112,28,MUTED,12,True)
    text('SETTINGS',40,45,RED,40,True);text('BRAINDANCE EDITOR',260,67,CYAN,16,True)
    button(1106,43,134,34,'BACK','close')
    line(40,92,1240,92,RED)
    # Left rail: category index, operational summary and key legend.
    plate(40,108,236,474,(13,16,25),RED_DIM,14)
    text('SYSTEM MODULES',54,119,MUTED,12,True)
    for i,(num,label,desc) in enumerate(TABS):
        y=146+i*68; r=rect(48,y,220,60);active=i==menu.tab;hot=r.collidepoint(mouse)
        plate(48,y,220,60,(27,61,66) if active else (30,17,27) if hot else (18,23,34),CYAN if active else RED_DIM,9)
        if active:box(48,y,4,60,CYAN)
        text(num,60,y+9,CYAN if active else RED,12,True)
        text(label,91,y+7,CYAN if active else RED,22,True)
        text(desc,91,y+33,WHITE if active else MUTED,12)
        menu.hit.append((r,'tab',i))
    line(54,430,262,430,RED_DIM)
    text('CURRENT PIPELINE',54,444,MUTED,12,True)
    text(format_value('input_kind',menu.base['input_kind']),54,465,WHITE,15,True,206)
    text(format_value('model',menu.base['model']),54,486,CYAN,13,False,206)
    text(format_value('renderer',menu.base['renderer']),54,505,MUTED,13,False,206)
    box(54,544,6,6,CYAN);text('LIVE CONTROL CHANNEL',68,539,CYAN,12,True,194)
    text('F  TOGGLE LIVE',54,558,MUTED,12)
    # Main panel. Twelve rows fit at the minimum supported window size.
    plate(296,108,944,474,(11,19,28),RED_DIM,14)
    text('0'+str(menu.tab+1)+'  /  '+HEADINGS[menu.tab],312,118,RED,23,True)
    text('STATUS',1223,124,MUTED,11,True,align='right')
    line(312,150,1224,150,RED_DIM)
    rows=menu.rows();menu.focus=max(0,min(menu.focus,len(rows)-1))
    rowh=34 if len(rows)>11 else 37;start=157
    for i,(key,label,choices) in enumerate(rows):
        yy=start+i*rowh; rr=rect(312,yy,912,rowh-3);focus=i==menu.focus;hover=rr.collidepoint(mouse)
        box(312,yy,912,rowh-3,(22,47,54) if focus else (23,30,42) if hover else (15,25,36) if i%2==0 else (17,28,39))
        if focus:box(312,yy,3,rowh-3,CYAN);line(315,yy,1224,yy,(44,94,99));line(315,yy+rowh-3,1224,yy+rowh-3,(44,94,99))
        text(label.upper(),324,yy+8,CYAN if focus else WHITE,15,focus,324)
        live=menu.is_visual(key);changed=not live and menu.values.get(key)!=menu.base.get(key)
        text('LIVE' if live else 'MOD' if changed else 'CFG',668,yy+11,CYAN if live else AMBER if changed else MUTED,11,True,44)
        val=menu.value(key,visual);accent=CYAN if live or focus else WHITE
        # Keep existing arrows for every discrete or numeric setting. The sliders
        # additionally accept clicks at any position and snap to available values.
        if choices=='file':
            field=rect(724,yy+3,377,28);plate(724,yy+3,377,28,(10,17,24),CYAN if menu.edit==key else RED_DIM,4)
            display=str(val or 'Enter file path')+(' |' if menu.edit==key else '')
            if menu.edit==key and len(display)>45:display='…'+display[-44:]
            elif val and len(display)>45:display=Path(str(val)).name
            text(display,733,yy+8,WHITE,14,False,358);menu.hit.append((field,'edit',key))
            button(1109,yy+3,109,28,'BROWSE','browse',key)
        elif isinstance(val,bool):
            button(970,yy+3,116,28,'ON' if val else 'OFF','toggle',(i,key),selected=val)
        else:
            button(724,yy+3,32,28,'<','change',(i,key,choices,-1))
            button(1186,yy+3,32,28,'>','change',(i,key,choices,1))
            if key in SLIDERS:
                lo,hi=choices[0],choices[-1];frac=max(0,min(1,(val-lo)/(hi-lo)))
                x0=769;length=310;steps=24
                for j in range(steps):
                    sx=x0+j*length/steps;box(sx,yy+13,length/steps-2,9,CYAN if (j+.5)/steps<=frac else (44,55,67))
                line(x0+frac*length,yy+8,x0+frac*length,yy+26,CYAN,2)
                menu.hit.append((rect(x0,yy+3,length,28),'slider',(i,key,choices)))
                text(format_value(key,val),1173,yy+8,accent,15,True,89,'right')
            elif key=='depth_colormap':
                from depth_palette import palette_rgb
                pal=palette_rgb(val)
                for j in range(64):box(770+j*2,yy+10,2,14,tuple(map(int,pal[j*255//63])))
                text(format_value(key,val),1173,yy+8,accent,15,True,265,'right')
            else:
                text(format_value(key,val),971,yy+8,accent,16,True,407,'center')
        # The row itself can be selected without changing its value.
        menu.hit.append((rr,'focus',i))
    if len(rows)<11:
        y0=start+len(rows)*rowh+15
        line(324,y0,1210,y0,RED_DIM)
        text('// '+('LOCAL MEDIA' if menu.tab==0 else 'LOCAL INFERENCE' if menu.tab==1 else 'WORLD COORDINATES'),324,y0+12,MUTED,12,True)
    if menu.tab==3 and menu.base['slam']:
        button(954,522,254,38,'RESET SLAM','reset_map')
    # Footer: concise help and pending status. Apply is intentionally explicit.
    dirty=menu.dirty; hot=menu.change_mode=='hot'
    box(40,594,1200,43,(16,23,33));line(40,594,1240,594,RED_DIM)
    text('SYSTEM NOTICE' if menu.message else 'MODULE INFO',52,603,AMBER if menu.message else RED,11,True)
    text(menu.message or HINTS[menu.tab],176,601,AMBER if menu.message else WHITE,14,False,1046)
    text(('MODEL CHANGE PENDING · NO RESTART' if hot else 'APPLY RESTARTS CAPTURE AND CLEARS MAP + REPLAY') if dirty else 'LIVE CHANGES APPLIED',52,620,AMBER if dirty else MUTED,11,True,1170)
    button(40,647,99,36,'QUIT','quit');button(149,647,122,36,'REVERT','reset')
    text('TAB  MODULE    /    UP DOWN  SELECT    /    LEFT RIGHT  ADJUST',296,650,MUTED,12,True,600)
    text('ESC  BACK  /  ENTER  APPLY',296,666,MUTED,12,True)
    button(921,647,319,36,('HOT SWAP' if hot else 'APPLY') if dirty else 'DONE','apply',primary=True)
