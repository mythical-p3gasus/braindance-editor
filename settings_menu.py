"""In-app settings, with live visual controls and explicit pipeline restarts."""
from pathlib import Path
import argparse
import contextlib
import io
import sys

from depth_models import MODELS, DEFAULT_SIZES
from onnx_depth import ONNX_MODELS
from depth_palette import PALETTES

DEPTH_HOT_KEYS={'model','device','precision','gpu_index','infer_size','depth_smoothing','depth_fps'}
VISION_KEYS={'vision','vision_device','vision_fps','vision_confidence'}


def initial_values(a):
    return dict(input_kind='demo' if a.demo else 'video' if a.video else a.source,
                camera=a.camera, right_camera=a.right_camera, kinect_index=a.kinect_index, backend=a.backend,
                video=a.video or '', stereo_calibration=a.stereo_calibration or '',
                stereo_algorithm=a.stereo_algorithm, camera_only=a.camera_only,
                resolution=(a.width,a.height), model=a.model, device=a.device,
                precision=a.precision, gpu_index=a.gpu_index, infer_size=a.infer_size,
                depth_fps=a.depth_fps, depth_smoothing=a.depth_smoothing,
                vision=a.vision,vision_device=a.vision_device,vision_fps=a.vision_fps,vision_confidence=a.vision_confidence,
                renderer='cpu' if a.software else 'strict' if a.opengl else 'auto',
                cloud_width=a.cloud_width, stride=a.stride, history=a.history,
                slam=a.slam, slam_fusion=a.slam_fusion, slam_voxel=a.slam_voxel, slam_history=a.slam_history)


def restart_argv(parser, original, current, values, visual):
    """Rebuild the CLI from parsed original args, preserving unrelated options."""
    raw=parser.parse_args(original)
    v=values; kind=v['input_kind']
    raw.source=kind if kind in ('kinect','stereo') else 'webcam'
    raw.demo=kind=='demo'; raw.video=None
    if kind=='video':
        path=Path(v['video']).expanduser()
        if not path.is_file(): raise ValueError('Choose an existing local video file.')
        raw.video=str(path.resolve())
    raw.camera=v['camera'];raw.right_camera=v['right_camera'];raw.kinect_index=v['kinect_index'];raw.backend=v['backend']
    raw.stereo_calibration=v['stereo_calibration'] or None
    raw.stereo_algorithm=v['stereo_algorithm']
    if kind=='stereo':
        if not raw.stereo_calibration or not Path(raw.stereo_calibration).expanduser().is_file(): raise ValueError('Choose a stereo calibration NPZ file.')
        raw.stereo_calibration=str(Path(raw.stereo_calibration).expanduser().resolve())
    if kind!='kinect':raw.slam_intrinsics=None
    raw.camera_only=v['camera_only'] and kind in ('webcam','video')
    raw.slam=v['slam'] and kind!='demo' and not raw.camera_only
    raw.width,raw.height=v['resolution'];raw.model=v['model'];raw.device=v['device'];raw.precision=v['precision'];raw.gpu_index=v['gpu_index']
    raw.infer_size=v['infer_size'];raw.depth_smoothing=v['depth_smoothing'];raw.depth_fps=v['depth_fps']
    raw.onnx_model_path=current.onnx_model_path if raw.model==current.model else None
    for key in VISION_KEYS:setattr(raw,key,v[key])
    if raw.model in ONNX_MODELS:raw.device='cpu';raw.precision='fp32'
    if raw.device in ('cpu','mps'):raw.precision='fp32'
    raw.software=v['renderer']=='cpu';raw.opengl=v['renderer']=='strict'
    raw.cloud_width=v['cloud_width'];raw.stride=v['stride'];raw.history=v['history']
    raw.slam_fusion=v['slam_fusion'];raw.slam_voxel=v['slam_voxel'];raw.slam_history=v['slam_history']
    for k,value in visual.items():setattr(raw,k,value)
    result=[];seen=set()
    for action in parser._actions:
        key=action.dest
        if key in seen or key=='help' or not action.option_strings or isinstance(action,argparse._StoreConstAction) and not isinstance(action,argparse._StoreTrueAction):continue
        seen.add(key);value=getattr(raw,key)
        if value is None:continue
        if isinstance(action,argparse._StoreTrueAction):
            if value:result.append(action.option_strings[0])
        else:
            # Keep explicitly chosen values, even when equal to defaults.
            result.extend([action.option_strings[0],str(value)])
    return result


class SettingsMenu:
    TABS=('INPUT','DEPTH AI','RENDER','MAPPING')
    def __init__(self,args):
        self.current=args; self.base=initial_values(args);self.values=self.base.copy()
        self.tab=0;self.active=False;self.focus=0;self.edit=None;self.message='';self.hit=[]
        self.progress=0.; self._animation_surface=None
    def show(self):self.active=True;self.message='';self.hit=[]
    def hide(self):self.active=False;self.edit=None;self.hit=[]
    @property
    def visible(self):return self.active or self.progress>0.
    @property
    def dirty(self):return self.values!=self.base
    @property
    def changed_keys(self):return {key for key,value in self.values.items() if value!=self.base[key]}
    @property
    def change_mode(self):
        changed=self.changed_keys
        if not changed:return 'none'
        allowed=set(VISION_KEYS) if self.base['input_kind']!='demo' else set()
        if self.base['input_kind'] in ('webcam','video') and not self.base['camera_only']:allowed|=DEPTH_HOT_KEYS
        return 'hot' if changed<=allowed else 'restart'
    def accept_config(self,args):
        # Commit only after a worker reports its actual configuration; rollback on failed load.
        new=initial_values(args)
        for key in new:
            if key in DEPTH_HOT_KEYS|VISION_KEYS or self.values[key]==self.base[key]:self.values[key]=new[key]
        self.base=new;self.current=args
    def advance(self,dt):
        # Reversible transition, independent of capture and inference.
        duration=.24 if self.active else .18
        self.progress=max(0.,min(1.,self.progress+(1 if self.active else -1)*max(0.,dt)/duration))
        if not self.visible:self.hit=[]
    @property
    def eased(self):
        t=self.progress
        return t*t*(3.-2.*t)
    def confirm(self,visual,parser,original,validate):
        if not self.dirty:
            self.hide()
            return None
        return self.apply(visual,parser,original,validate)
    def rows(self):
        v=self.values;kind=v['input_kind']
        if self.tab==0:
            rows=[('input_kind','Capture source',('webcam','video','kinect','stereo','demo'))]
            if kind in ('webcam','stereo'):rows.append(('camera','Camera index',tuple(range(16))))
            if kind=='webcam':rows.append(('backend','Camera driver',('auto','dshow','msmf','v4l2','avfoundation')))
            if kind=='stereo':rows.extend([('right_camera','Right camera index',tuple(range(16))),('stereo_calibration','Calibration file','file'),('stereo_algorithm','Stereo algorithm',('sgbm','bm'))])
            if kind=='kinect':rows.append(('kinect_index','Kinect device index',tuple(range(8))))
            if kind=='video':rows.append(('video','Local video file','file'))
            if kind in ('webcam','stereo'):rows.append(('resolution','Capture resolution',((320,240),(640,480),(960,540),(1280,720),(1920,1080))))
            if kind in ('webcam','video'):rows.append(('camera_only','RGB preview only',(False,True)))
            rows.append(('depth_fps','Depth FPS',(2,5,8,10,15,20,24,30,45,60)))
            return rows
        if self.tab==1:
            m=v['model']; size=DEFAULT_SIZES[m]
            sizes=(size,) if m.startswith('fastdepth') or m in ('depth-pro','midas-small') else (128,192,256,320,384,448,512,640) if m=='zipdepth' else (140,196,224,280,336,392,448,518,644,784)
            return [('model','Depth model',tuple(MODELS)),('device','Inference device',('auto','cpu','cuda','mps')),('precision','Precision',('fp32','fp16','bf16')),('gpu_index','GPU index',tuple(range(8))),('infer_size','Model input size',sizes),('depth_smoothing','Depth smoothing',(0.,.1,.2,.35,.5,.6,.75,.9,.95)),('vision','Object detection',(False,True)),('vision_device','Vision device',('cpu','cuda')),('vision_fps','Detection FPS',(1,2,5,8,10,15,20,30)),('vision_confidence','Detection confidence',(.2,.3,.4,.5,.6,.7,.8,.9))]
        if self.tab==2:
            return [('renderer','Renderer',('auto','cpu','strict')),('layer','Layer',('visual','depth','thermal')),('depth_colormap','Depth colormap',PALETTES),('particle_style','Point shape',('gather','gather-square')),('point_size','Point size (px)',tuple(round(1+i*.5,1) for i in range(23))),('particle_density','Particle density',(.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.)),('particle_drift','Particle drift',(0.,.1,.2,.28,.4,.6,.8,1.)),('particle_background','Background',('black','white')),('splash_duration','Scatter duration (s)',(.5,1.,1.6,2.,2.5,3.,5.,8.,10.)),('cloud_width','Point cloud width',(224,320,480,640,960,1280,1920)),('stride','Sampling stride',(1,2,3,4,5,6,8)),('history','Replay buffer (frames)',(4,8,15,30,60,120))]
        return [('slam','SLAM',(False,True)),('slam_fusion','Map fusion',('voxel','tsdf')),('slam_voxel','Voxel size (map units)',(.01,.02,.025,.04,.05,.08,.1,.2)),('slam_history','Map replay (frames)',(4,8,15,30,60,120))]
    @staticmethod
    def is_visual(key):return key in ('layer','depth_colormap','particle_style','point_size','particle_density','particle_drift','particle_background','splash_duration')
    def value(self,key,visual):return visual[key] if self.is_visual(key) else self.values[key]
    def change(self,key,choices,direction,visual):
        if choices=='file':self.edit=key;return
        old=self.value(key,visual)
        if old in choices:idx=(choices.index(old)+direction)%len(choices)
        elif isinstance(old,(float,int)) and not isinstance(old,bool) and isinstance(choices[0],(float,int)):
            eligible=[i for i,x in enumerate(choices) if (x>old if direction>0 else x<old)]
            idx=(eligible[0] if direction>0 else eligible[-1]) if eligible else (0 if direction>0 else len(choices)-1)
        else:idx=0 if direction>0 else len(choices)-1
        self.set_choice(key,choices[idx],visual)
    def set_choice(self,key,new,visual):
        old=self.value(key,visual)
        if self.is_visual(key):visual[key]=new
        else:
            self.values[key]=new
            if key=='model' and new!=old:
                self.values['infer_size']=DEFAULT_SIZES[new];self.values['depth_smoothing']=.35 if new in ONNX_MODELS else 0.
                if new in ONNX_MODELS:self.values.update(device='cpu',precision='fp32')
            if key=='device' and new in ('cpu','mps'):self.values['precision']='fp32'
            if (key=='input_kind' and new=='demo') or (key=='camera_only' and new):self.values['slam']=False
            self.focus=min(self.focus,len(self.rows())-1)
        self.message=''
    def browse(self,key):
        # A separate process avoids mixing SDL and Tk event loops. Text entry also works without Tk.
        import subprocess
        code='''import tkinter as t\nfrom tkinter import filedialog\nr=t.Tk();r.withdraw();r.attributes('-topmost',True)\np=filedialog.askopenfilename(title=sys.argv[1],filetypes=[(sys.argv[2],sys.argv[3]),('All files','*')]);print(p);r.destroy()'''
        code='import sys\n'+code
        try:
            title,desc,pattern=('Open video','Video files','*.mp4 *.avi *.mov *.mkv *.webm *.m4v') if key=='video' else ('Open stereo calibration','NumPy calibration','*.npz')
            out=subprocess.run([sys.executable,'-c',code,title,desc,pattern],capture_output=True,text=True)
            if out.returncode:raise RuntimeError(out.stderr.strip())
            if out.stdout.strip():self.values[key]=out.stdout.strip();self.edit=None;self.message='File selected. Apply to open.'
        except Exception:
            self.edit=key;self.message='File dialog unavailable. Type or paste the local file path.'
    def apply(self,visual,parser,original,validate):
        try:
            cli=restart_argv(parser,original,self.current,self.values,visual)
            buf=io.StringIO()
            with contextlib.redirect_stderr(buf):
                try:validate(cli)
                except SystemExit:raise ValueError(buf.getvalue().strip().splitlines()[-1].split('error: ')[-1])
            return cli
        except (ValueError,OSError) as exc:self.message=str(exc);return None
    def event(self,e,visual,parser,original,validate):
        import pygame as pg
        rows=self.rows()
        if e.type==pg.DROPFILE:
            self.values.update(input_kind='video',video=e.file,camera_only=False);self.tab=0;self.focus=0;self.message='Video selected. Apply to open.';return None
        if not self.active:
            if e.type==pg.KEYDOWN and e.key==pg.K_ESCAPE:self.show()
            return None
        if e.type==pg.KEYDOWN:
            if e.key==pg.K_ESCAPE:
                if self.edit:self.edit=None
                else:self.hide()
            elif self.edit:
                if e.key in (pg.K_RETURN,pg.K_KP_ENTER):self.edit=None
                elif e.key==pg.K_BACKSPACE:self.values[self.edit]=self.values[self.edit][:-1]
                elif e.key==pg.K_v and e.mod & pg.KMOD_CTRL:
                    try:
                        pg.scrap.init(); data=pg.scrap.get(pg.SCRAP_TEXT)
                        if data:self.values[self.edit]+=data.decode('utf-8',errors='replace').strip('\0\r\n')
                    except Exception:self.message='Clipboard unavailable; use Browse or type the path.'
            elif e.key==pg.K_TAB:self.tab=(self.tab+(-1 if e.mod&pg.KMOD_SHIFT else 1))%len(self.TABS);self.focus=0
            elif e.key in (pg.K_UP,pg.K_DOWN):self.focus=(self.focus+(-1 if e.key==pg.K_UP else 1))%len(rows)
            elif e.key in (pg.K_LEFT,pg.K_RIGHT):
                k,_,choices=rows[min(self.focus,len(rows)-1)];self.change(k,choices,-1 if e.key==pg.K_LEFT else 1,visual)
            elif e.key in (pg.K_RETURN,pg.K_KP_ENTER):return self.confirm(visual,parser,original,validate)
        elif e.type==pg.TEXTINPUT and self.edit:self.values[self.edit]+=e.text
        elif e.type==pg.MOUSEBUTTONDOWN and e.button==1 and self.progress>=1.:
            for rect,action,payload in self.hit:
                if not rect.collidepoint(e.pos):continue
                self.edit=None
                if action=='tab':self.tab=payload;self.focus=0
                elif action=='close':self.hide()
                elif action=='apply':return self.confirm(visual,parser,original,validate)
                elif action=='quit':return 'quit'
                elif action=='reset_map':return 'reset_map'
                elif action=='reset':self.values=self.base.copy();self.message='Pipeline settings reverted.'
                elif action=='browse':self.browse(payload)
                elif action=='edit':self.edit=payload
                elif action=='change':
                    self.focus,key,choices,direction=payload;self.change(key,choices,direction,visual)
                elif action=='slider':
                    self.focus,key,choices=payload
                    fraction=max(0.,min(1.,(e.pos[0]-rect.x)/max(1,rect.w-1)))
                    target=choices[0]+fraction*(choices[-1]-choices[0])
                    self.set_choice(key,min(choices,key=lambda v:abs(v-target)),visual)
                elif action=='toggle':
                    self.focus,key=payload;self.set_choice(key,not self.value(key,visual),visual)
                elif action=='focus':self.focus=payload
                break
        return None
    def draw(self,surface,visual,hud):
        from cyber_menu import draw_menu
        import pygame as pg
        if not self.visible:return
        if self.progress>=1. and self.active:
            draw_menu(self,surface,visual,hud)
            return
        # Fade and slide the menu only; keep the live HUD and 3D scene stationary.
        if self._animation_surface is None or self._animation_surface.get_size()!=surface.get_size():
            self._animation_surface=pg.Surface(surface.get_size(),pg.SRCALPHA)
        frame=self._animation_surface
        frame.set_alpha(255);frame.fill((0,0,0,0))
        draw_menu(self,frame,visual,hud)
        self.hit=[]  # no invisible or displaced mouse targets during motion
        frame.set_alpha(round(255*self.eased))
        surface.blit(frame,(0,round((1-self.eased)*min(32,surface.get_height()*.045))))
