#!/usr/bin/env python3
"""Braindance Editor — launch with python main.py."""
import argparse, collections, math, time, logging, sys, platform, os, importlib.metadata
from pathlib import Path
from diagnostics import Diagnostics

from depth_models import MODELS, DEFAULT_SIZES, METRIC_MODELS
from onnx_depth import ONNX_MODELS
from depth_palette import PALETTES, DEFAULT_PALETTE
MODEL_CHOICES=tuple(MODELS)


def make_parser():
    p=argparse.ArgumentParser(description='Live webcam RGB-D Braindance Editor')
    p.add_argument('--camera',type=int,default=0);p.add_argument('--video',help='Use a local video instead of a webcam');p.add_argument('--demo',action='store_true',help='Offline synthetic scene; no AI model or webcam')
    p.add_argument('--source',choices=['webcam','kinect','stereo'],default='webcam',help='Webcam AI, Kinect v1 RGB-D, or calibrated stereo cameras')
    p.add_argument('--kinect',dest='source',action='store_const',const='kinect',help='Shortcut for --source kinect')
    p.add_argument('--kinect-index',type=int,default=0,help='Kinect device index (not an OpenCV camera index)')
    p.add_argument('--kinect-library',help='Optional explicit path to libfreenect_sync shared library')
    p.add_argument('--kinect-near',type=float,default=.5,help='Minimum measured depth in meters')
    p.add_argument('--kinect-far',type=float,default=5.,help='Maximum measured depth in meters')
    p.add_argument('--right-camera',type=int,default=1,help='Right stereo camera index')
    p.add_argument('--stereo-calibration',help='NPZ calibration from calibrate_stereo.py (meters)')
    p.add_argument('--stereo-algorithm',choices=['sgbm','bm'],default='sgbm')
    p.add_argument('--stereo-disparities',type=int,default=128,help='Disparity search range, multiple of 16')
    p.add_argument('--metric-near',type=float,default=.15)
    p.add_argument('--metric-far',type=float,default=20.)
    p.add_argument('--model',choices=MODEL_CHOICES,default=MODEL_CHOICES[0],help='Select local depth model at launch')
    p.add_argument('--onnx-model-path',help='Override the selected ONNX graph with a local compatible model')
    p.add_argument('--onnx-threads',type=int,default=0,help='ORT intra-op CPU threads; 0 selects up to 4')
    p.add_argument('--depth-smoothing',type=float,default=None,help='Temporal blend 0..0.95; default 0.35 for ONNX, 0 otherwise')
    p.add_argument('--zipdepth-dir',default=str(Path(__file__).resolve().parent/'vendor'/'ZipDepth'))
    p.add_argument('--zipdepth-checkpoint',help='Optional path to official ZipDepth base checkpoint')
    p.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    p.add_argument('--gpu-index',type=int,default=0,help='CUDA/ROCm device index')
    p.add_argument('--precision',choices=['fp32','fp16','bf16'],default='fp32',help='Optional GPU mixed precision; FP32 is the compatibility default')
    group=p.add_mutually_exclusive_group();group.add_argument('--software',action='store_true',help='Force CPU renderer');group.add_argument('--opengl',action='store_true',help='Require hardware OpenGL; default tries OpenGL and falls back')
    p.add_argument('--layer',choices=['visual','depth','thermal'],default='visual',help='Initial visualization layer')
    p.add_argument('--depth-colormap',choices=PALETTES,default=DEFAULT_PALETTE,help='Depth layer color palette (live adjustable)')
    p.add_argument('--particle-style',choices=['gather','gather-square'],default='gather',help='Gather particle shape (circular or square; both perspective-scaled and animated)')
    p.add_argument('--point-size',type=float,default=6.0,help='Base point diameter in screen pixels')
    p.add_argument('--particle-density',type=float,default=1.,help='Fraction of existing points to display (0.05..1)')
    p.add_argument('--particle-drift',type=float,default=0.,help='Optional visual-only right-side drift amplitude (0..1)')
    p.add_argument('--particle-background',choices=['black','white'],default='black')
    p.add_argument('--splash-duration',type=float,default=1.6,help='Scatter/return animation duration in seconds')
    p.add_argument('--slam',action='store_true',help='Persistent SLAM map (Kinect, stereo, webcam/video AI)')
    p.add_argument('--slam-fusion',choices=['voxel','tsdf'],default='voxel',help='CPU voxel fusion or optional Open3D TSDF')
    p.add_argument('--slam-voxel',type=float,default=.025,help='Map voxel size in meters')
    p.add_argument('--slam-map-fps',type=float,default=4,help='Maximum map snapshot publication rate')
    p.add_argument('--slam-max-points',type=int,default=200000,help='Voxel capacity / TSDF display point limit')
    p.add_argument('--slam-max-radius',type=float,default=8.,help='Maximum integration camera distance from origin in meters')
    p.add_argument('--slam-keyframes',type=int,default=35)
    p.add_argument('--slam-min-inliers',type=int,default=24)
    p.add_argument('--slam-history',type=int,default=30,help='Number of map snapshots retained in replay history')
    p.add_argument('--slam-intrinsics',help='Optional Kinect registered RGB calibration NPZ with K and size')
    p.add_argument('--vision',action='store_true',help='Enable independent SSDLite object detector')
    p.add_argument('--vision-device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--vision-fps',type=float,default=5.)
    p.add_argument('--vision-confidence',type=float,default=.5)
    p.add_argument('--camera-only',action='store_true',help='Show raw camera without loading the AI model')
    p.add_argument('--backend',choices=['auto','dshow','msmf','v4l2','avfoundation'],default='auto')
    p.add_argument('--width',type=int,default=640);p.add_argument('--height',type=int,default=480);p.add_argument('--cloud-width',type=int,default=960);p.add_argument('--stride',type=int,default=1);p.add_argument('--infer-size',type=int,default=None,help='Depth Anything multiple of 14; ZipDepth multiple of 32; MiDaS fixed 256; Depth Pro fixed 1536');p.add_argument('--depth-fps',type=float,default=30);p.add_argument('--fov',type=float,default=None,help='Approximate camera horizontal field of view');p.add_argument('--history',type=int,default=30,help='Maximum reconstructed frames in RAM');p.add_argument('--window-width',type=int,default=1280);p.add_argument('--window-height',type=int,default=720)
    p.add_argument('--verbose',action='store_true',help='Print every camera frame and inference/render stage')
    p.add_argument('--status-interval',type=float,default=2.0,help='Seconds between status reports')
    return p


def options(argv=None):
    p=make_parser()
    a=p.parse_args(argv)
    if a.slam and (a.camera_only or a.demo):p.error('--slam requires a depth source; RGB-only and demo are unsupported')
    if a.slam and (not .005<=a.slam_voxel<=.5 or not .1<=a.slam_map_fps<=30 or a.slam_max_points<100 or a.slam_max_radius<=0 or a.slam_keyframes<2 or a.slam_min_inliers<8 or a.slam_history<1):p.error('Invalid SLAM mapping settings')
    if a.slam_intrinsics and a.source!='kinect':p.error('--slam-intrinsics is for Kinect; stereo uses its rectified calibration')
    if a.source=='kinect' and (a.video or a.demo):p.error('--source kinect cannot be combined with --video or --demo')
    if a.kinect_index<0 or not 0<a.kinect_near<a.kinect_far<=10:p.error('Invalid Kinect index or depth range (0 < near < far <= 10 m)')
    if a.source=='stereo' and (a.demo or a.video or not a.stereo_calibration or a.right_camera==a.camera):p.error('Stereo requires --stereo-calibration, distinct camera indices, and no --video/--demo')
    if not 0<a.metric_near<a.metric_far or a.stereo_disparities<16 or a.stereo_disparities%16:p.error('Invalid metric range or stereo disparity count')
    a.fov_explicit=a.fov is not None
    if a.fov is None:a.fov=62 if a.source=='kinect' else 70
    if a.infer_size is None:a.infer_size=DEFAULT_SIZES[a.model]
    if a.depth_smoothing is None:a.depth_smoothing=.35 if a.model in ONNX_MODELS else 0.
    if not 0<=a.depth_smoothing<=.95 or a.onnx_threads<0:p.error('Invalid smoothing or ONNX thread count')
    if a.source=='webcam' and a.model in ONNX_MODELS and not (a.demo or a.camera_only):
        if a.device not in ('auto','cpu'):p.error('ONNX models use CPU inference; choose --device auto or cpu')
        if a.precision!='fp32':p.error('ONNX precision is baked into the graph; omit --precision')
        if a.model.startswith('fastdepth') and a.infer_size!=224:p.error('FastDepth uses fixed 224 input')
    if a.source=='webcam' and a.model=='depth-pro' and a.infer_size!=1536:p.error('Depth Pro uses fixed 1536 input')
    if a.source=='webcam' and a.model=='midas-small' and a.infer_size!=256:p.error('MiDaS Small uses its official fixed 256 input transform')
    if a.source=='webcam' and a.model=='zipdepth' and a.infer_size%32:p.error('ZipDepth inference size must be a multiple of 32')
    if a.source=='webcam' and a.model.startswith('depth-anything') and a.infer_size%14:p.error('Depth Anything inference size must be a multiple of 14')
    if a.gpu_index<0:p.error('GPU index must be nonnegative')
    if not (1<=a.point_size<=12 and .05<=a.particle_density<=1 and 0<=a.particle_drift<=1 and .2<=a.splash_duration<=10):p.error('Invalid particle size, density, drift or splash duration')
    if not .1<=a.vision_fps<=60 or not 0<=a.vision_confidence<=1:p.error('Invalid vision FPS or confidence')
    if a.status_interval<=0:p.error('Status interval must be positive')
    if a.stride<1 or a.cloud_width<32 or a.depth_fps<=0 or a.history<1 or not 15<a.fov<150 or (a.source!='kinect' and a.infer_size<112) or a.width<1 or a.height<1 or a.window_width<800 or a.window_height<450:p.error('Invalid dimensions, stride, frame rate, FOV, history, or inference size.')
    return a


def export_ply(points):
    import numpy as np
    stamp=time.strftime('%Y%m%d-%H%M%S');path=Path('exports')/f'braindance-{stamp}.ply';path.parent.mkdir(exist_ok=True)
    data=np.empty(len(points),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')]);
    for i,n in enumerate(('x','y','z')):data[n]=points[:,i]
    for i,n in enumerate(('r','g','b')):data[n]=np.clip(points[:,3+i]*255,0,255).astype(np.uint8)
    with path.open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'%len(points)).encode());f.write(data.tobytes())
    return path


def main():
    args=options()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler('braindance.log',mode='a',encoding='utf-8')])
    logging.info('Braindance startup: %s',vars(args))
    diag=Diagnostics(args.status_interval,args.verbose); diag.stage('APP','Importing dependencies'); diag.start()
    try: restart=run(args,diag)
    except Exception:
        diag.stage('APP','Fatal error'); raise
    finally: diag.close()
    if restart is not None:
        logging.info('[SETTINGS] Restarting with %s',restart)
        logging.shutdown()
        os.execv(sys.executable,[sys.executable,str(Path(__file__).resolve()),*restart])

def run(args,diag):
    logging.info('[SYSTEM] Python %s | %s | CPU count=%s | cwd=%s',sys.version.split()[0],platform.platform(),os.cpu_count(),Path.cwd())
    for package in ('numpy','opencv-python','pygame','moderngl','torch','transformers','Pillow','onnxruntime'):
        try: logging.info('[DEPENDENCY] %s=%s',package,importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:
            if (args.source in ('kinect','stereo') or args.model in ONNX_MODELS) and package in ('torch','transformers','Pillow'):logging.info('[DEPENDENCY] %s not needed for hardware/algorithmic depth mode',package)
            elif package=='onnxruntime' and args.model not in ONNX_MODELS:logging.info('[DEPENDENCY] ONNX Runtime optional / not selected')
            else:logging.warning('[DEPENDENCY] %s not installed',package)
    import numpy as np
    from geometry import basis, projection, view_matrix
    import pygame
    from capture import Capture
    from renderer import GLRenderer, SoftwareRenderer, is_software_gl
    from hud import HUD
    from particles import ParticleView, splash_envelope
    from settings_menu import SettingsMenu, DEPTH_HOT_KEYS, VISION_KEYS, initial_values
    diag.stage('APP','Initializing pygame / display'); logging.info('[DISPLAY] pygame init result=%s',pygame.init()); pygame.display.set_caption('BRAINDANCE EDITOR // RGB-D')
    w,h=args.window_width,args.window_height
    diag.stage('RENDER','Creating display / renderer')
    try:
        renderer=SoftwareRenderer(w,h) if args.software else GLRenderer(w,h)
        if isinstance(renderer,GLRenderer):
            gl_name=renderer.ctx.info.get('GL_RENDERER','')
            logging.info('[OPENGL] Selected renderer: %s',gl_name)
            if is_software_gl(gl_name):raise RuntimeError(f'OpenGL is using a software implementation: {gl_name}')
    except Exception as e:
        if args.opengl:raise
        logging.exception('OpenGL unavailable, using software renderer');pygame.display.quit();pygame.display.init();pygame.display.set_caption('BRAINDANCE EDITOR // RGB-D');renderer=SoftwareRenderer(w,h)
    render_name='OPENGL' if isinstance(renderer,GLRenderer) else 'SOFTWARE'
    logging.info('Renderer: %s | SDL driver=%s | window=%s',render_name,pygame.display.get_driver(),pygame.display.get_window_size())
    if isinstance(renderer,GLRenderer): logging.info('[OPENGL] %s', {k:renderer.ctx.info.get(k) for k in ('GL_VENDOR','GL_RENDERER','GL_VERSION')})
    diag.stage('RENDER',f'{render_name} ready'); diag.update(renderer=render_name,window=f'{w}x{h}')
    hud=HUD();capture=Capture(args,diag);capture.start();clock=pygame.time.Clock()
    live=True;playing=False;grab=False;running=True;history=collections.deque(maxlen=args.slam_history if args.slam else args.history);index=0;last_seq=-1;shown=None;pos=np.zeros(3,np.float32);yaw=pitch=0.;layer=('visual','depth','thermal').index(args.layer);point_size=args.point_size;next_play=0.;start=time.monotonic();notice='';notice_until=0
    particle_view=ParticleView(args.particle_style,args.particle_density,args.particle_drift,args.particle_background,depth_colormap=args.depth_colormap); renderer.particle_view=particle_view; splash_start=-float('inf'); saved_drift=args.particle_drift or .28
    from scanner import ReplayAnchors
    replay_anchors=ReplayAnchors()
    menu=SettingsMenu(args); parser=make_parser(); restart=None; pygame.key.stop_text_input()
    render_count=0; last_mode=None; diag.stage('APP','Main loop running')
    def freeze():
        nonlocal live,playing,index
        if live:logging.info('[INPUT] Freeze live feed');live=False;playing=False;capture.set_paused(True);index=max(0,len(history)-1)
    def toggle_live():
        nonlocal live,playing,index
        if live:freeze()
        else:logging.info('[INPUT] Resume live capture (viewpoint preserved)');live=True;playing=False;capture.set_paused(False);index=max(0,len(history)-1)
    def set_grab(value):
        nonlocal grab
        if value!=grab: logging.info('[INPUT] Mouse capture=%s',value)
        grab=value;pygame.event.set_grab(value);pygame.mouse.set_visible(not value);pygame.mouse.get_rel()
    def reset_map():
        nonlocal shown,index,playing,yaw,pitch,notice,notice_until
        if not args.slam:
            return
        capture.request_map_reset();history.clear();replay_anchors.clear();shown=None;index=0;playing=False;pos[:]=0;yaw=pitch=0.
        renderer.upload(np.empty((0,7),np.float32))
        notice='MAP RESET REQUESTED' if live else 'MAP CLEARED / F TO START NEW MAP'
        notice_until=time.monotonic()+4
    try:
        while running:
            dt=min(clock.tick(60)/1000,.1);now=time.monotonic()
            result=capture.take_depth_result()
            if result is not None:
                actual,err=result
                map_changed=args.slam and not err and any(getattr(actual,k)!=getattr(args,k) for k in ('model','infer_size','onnx_model_path'))
                if map_changed:
                    history.clear();replay_anchors.clear();shown=None;index=0;playing=False;pos[:]=0;yaw=pitch=0.
                    renderer.upload(np.empty((0,7),np.float32))
                for key in DEPTH_HOT_KEYS|{'onnx_model_path'}:setattr(args,key,getattr(actual,key))
                if capture.vision is not None:capture.vision.configure(args)
                menu.accept_config(args)
                notice=err or ('DEPTH MODEL READY / NEW SLAM MAP' if map_changed else 'DEPTH MODEL READY / '+args.model);notice_until=now+6
            if live:
                with capture.lock: item=capture.latest; resume_after=capture.resume_after
                if item is not None and item[0]!=last_seq and (args.demo or item[0]>resume_after):
                    last_seq=item[0];history.append(item);index=len(history)-1
            visual=dict(layer=('visual','depth','thermal')[layer],particle_style=particle_view.style, depth_colormap=particle_view.depth_colormap, point_size=point_size, particle_density=particle_view.density, particle_drift=particle_view.drift, particle_background=particle_view.background, splash_duration=args.splash_duration)
            for e in pygame.event.get():
                if e.type==pygame.QUIT:running=False
                elif e.type==pygame.VIDEORESIZE:
                    w,h=max(1,e.w),max(1,e.h);renderer.resize(w,h)
                elif e.type==getattr(pygame,'WINDOWFOCUSLOST',-1):set_grab(False)
                elif restart is not None:continue
                elif menu.visible or e.type==pygame.DROPFILE:
                    if not menu.active and e.type==pygame.DROPFILE:menu.show();set_grab(False)
                    if e.type==pygame.KEYDOWN and e.key==pygame.K_f and not menu.edit:
                        toggle_live();continue
                    result=menu.event(e,visual,parser,sys.argv[1:],options)
                    if menu.edit:pygame.key.start_text_input()
                    else:pygame.key.stop_text_input()
                    if result=='quit':running=False;break
                    if result=='reset_map':
                        reset_map();menu.message='SLAM reset. Map and replay cleared. F resumes if paused.';continue
                    if result is not None:
                        if capture.depth_busy:
                            menu.message='Depth model switch in progress. Wait for the status to finish.'
                        elif menu.change_mode=='hot':
                            candidate=options(result); changed=menu.changed_keys
                            try:
                                if changed & DEPTH_HOT_KEYS:capture.request_depth(candidate)
                                if changed & VISION_KEYS or ('gpu_index' in changed and capture.vision is not None):
                                    if capture.vision is not None:capture.vision.configure(candidate)
                                    for key in VISION_KEYS:setattr(args,key,getattr(candidate,key))
                                if not changed & DEPTH_HOT_KEYS:menu.accept_config(args)
                                menu.hide();notice='DEPTH MODEL SWITCH QUEUED' if changed & DEPTH_HOT_KEYS else 'VISION SETTINGS APPLIED';notice_until=now+5
                            except ValueError as exc:menu.message=str(exc)
                        else:restart=result;menu.hide();break
                    layer=('visual','depth','thermal').index(visual['layer']);point_size=visual['point_size'];particle_view.style=visual['particle_style'];particle_view.density=visual['particle_density'];particle_view.drift=visual['particle_drift'];particle_view.background=visual['particle_background'];particle_view.depth_colormap=visual['depth_colormap'];args.splash_duration=visual['splash_duration']
                    if particle_view.drift:saved_drift=particle_view.drift
                elif e.type==pygame.MOUSEBUTTONDOWN and e.button==1:
                    tx=int(w*.27);tw=int(w*.46)
                    if not grab and tx<=e.pos[0]<=tx+tw and 10<=e.pos[1]<=int(h*.14) and history:
                        freeze();index=round((e.pos[0]-tx)/tw*(len(history)-1));playing=False
                    else:set_grab(True)
                elif e.type==pygame.MOUSEMOTION and grab:
                    dx,dy=e.rel
                    if history and (dx or dy):yaw+=dx*.13;pitch=float(np.clip(pitch-dy*.13,-89,89))
                elif e.type==pygame.KEYDOWN:
                    if e.key==pygame.K_ESCAPE:
                        set_grab(False);menu.show();visual.update(layer=('visual','depth','thermal')[layer],particle_style=particle_view.style,depth_colormap=particle_view.depth_colormap,point_size=point_size,particle_density=particle_view.density,particle_drift=particle_view.drift,particle_background=particle_view.background,splash_duration=args.splash_duration)
                    elif e.key==pygame.K_f:toggle_live()
                    elif e.key==pygame.K_t:layer=(layer+1)%3
                    elif e.key==pygame.K_g:particle_view.style='gather-square' if particle_view.style=='gather' else 'gather'
                    elif e.key==pygame.K_h:splash_start=now
                    elif e.key==pygame.K_u:
                        if particle_view.drift: saved_drift=particle_view.drift;particle_view.drift=0.
                        else:particle_view.drift=saved_drift
                    elif e.key==pygame.K_b:particle_view.background='white' if particle_view.background=='black' else 'black'
                    elif e.key==pygame.K_LEFTBRACKET:particle_view.density=max(.05,round(particle_view.density-.1,2))
                    elif e.key==pygame.K_RIGHTBRACKET:particle_view.density=min(1.,round(particle_view.density+.1,2))
                    elif e.key==pygame.K_r:pos[:]=0;yaw=pitch=0.
                    elif args.slam and e.key==pygame.K_j:
                        with capture.lock: sensor_view=capture.slam_view
                        if sensor_view is not None:pos[:],yaw,pitch=sensor_view
                    elif args.slam and e.key==pygame.K_m:reset_map()
                    elif e.key==pygame.K_q:set_grab(not grab)
                    elif e.key==pygame.K_SPACE:
                        if live:freeze()
                        elif history:
                            playing=not playing
                            if playing and index==len(history)-1:index=0
                            next_play=now
                    elif e.key in (pygame.K_LEFT,pygame.K_RIGHT):
                        if history:
                            freeze();playing=False;index=max(0,min(len(history)-1,index+(-1 if e.key==pygame.K_LEFT else 1)))
                    elif e.key in (pygame.K_EQUALS,pygame.K_KP_PLUS):point_size=min(12,point_size+.5)
                    elif e.key in (pygame.K_MINUS,pygame.K_KP_MINUS):point_size=max(1,point_size-.5)
                    elif e.key==pygame.K_p and shown is not None:
                        try:notice='EXPORTED '+str(export_ply(shown[2]))
                        except OSError as err:notice=str(err)
                        notice_until=now+5
                    elif e.key==pygame.K_F11:pygame.display.toggle_fullscreen();w,h=pygame.display.get_window_size();renderer.resize(w,h)
            if not running:break
            keys=pygame.key.get_pressed();f,r,u=basis(yaw,pitch);move=np.zeros(3,np.float32)
            if keys[pygame.K_w]:move+=f
            if keys[pygame.K_s]:move-=f
            if keys[pygame.K_d]:move+=r
            if keys[pygame.K_a]:move-=r
            if keys[pygame.K_v]:move[1]+=1
            if keys[pygame.K_c]:move[1]-=1
            norm=np.linalg.norm(move)
            if not menu.visible and history and norm>0 and pygame.key.get_focused():pos+=move/norm*dt*(3.5 if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] else 1.3)
            if playing and history and now>=next_play:
                if index>=len(history)-1:playing=False
                else:
                    delta=history[index+1][1]-history[index][1];index+=1;next_play=now+max(.025,min(2,delta))
            item=history[index] if history else None
            if item is not None and item is not shown:
                first_cloud=shown is None
                diag.stage('RENDER','Uploading point cloud',detail=True); renderer.upload(item[2]);shown=item
                if first_cloud or args.verbose: logging.info('[RENDER] Uploaded %d points',len(item[2]))
            elapsed=max(0,(shown[1]-start) if shown is not None else now-start)
            with capture.lock: raw=capture.frame
            preview=raw is not None and shown is None
            state=dict(model='DEMO' if args.demo else 'RGB ONLY' if args.camera_only else 'KINECT V1 / RGB-D' if args.source=='kinect' else 'STEREO / '+args.stereo_algorithm.upper() if args.source=='stereo' else args.model.upper(),metric=args.source in ('kinect','stereo') or args.model in METRIC_MODELS,depth_kind='NO DEPTH' if args.camera_only else 'SYNTHETIC' if args.demo else 'MEASURED / METERS' if args.source=='kinect' else 'STEREO / METERS' if args.source=='stereo' else 'ESTIMATED / METERS' if args.model in METRIC_MODELS else 'RELATIVE / NOT METRIC',native=args.source in ('kinect','stereo'),preview=preview,layer=('VISUAL','DEPTH','THERMAL')[layer],layer_id=layer,live=live,points=len(shown[2]) if shown else 0,ms=capture.ms,device=capture.device,camera=capture.camera_status,status=capture.status,renderer=render_name,fps=clock.get_fps(),history=len(history),fraction=index/max(1,len(history)-1) if history else 0,time=f'{int(elapsed)//60:02}:{int(elapsed)%60:02}',size=point_size,error=capture.error or (notice if now<notice_until else ''))
            if args.source=='webcam' and not (args.demo or args.camera_only) and shown is not None:
                with capture.lock: cloud_model=capture.depth_labels.get(shown[0],args.model)
                state.update(model=cloud_model.upper(),metric=cloud_model in METRIC_MODELS,depth_kind='ESTIMATED / METERS' if cloud_model in METRIC_MODELS else 'RELATIVE / NOT METRIC')
            if capture.depth_busy:state['status']='HOT SWAP / '+capture.status
            if capture.vision is not None:
                enabled,vstatus,vresult,verror=capture.vision.snapshot()
                state.update(vision_enabled=enabled,vision_status=vstatus,vision_result=vresult,vision_error=verror)
            particle_view.time=now-start;particle_view.splash=splash_envelope(now-splash_start,args.splash_duration)
            state.update(depth_colormap=particle_view.depth_colormap,particle_style=particle_view.style.upper(),particle_density=particle_view.density,particle_drift=particle_view.drift)
            if args.slam:
                state.update(slam=True,slam_fusion=args.slam_fusion.upper(),slam_status=capture.slam_status,depth_kind='MAP / EST. M' if args.source=='webcam' and state['metric'] else 'MAP / RELATIVE UNITS' if args.source=='webcam' else 'MAP / METERS',model=('AI SLAM / '+args.model.upper() if args.source=='webcam' else 'RGB-D SLAM / '+args.slam_fusion.upper()))
            mode=(state['layer'],live,playing,preview,shown is not None)
            if mode!=last_mode:
                logging.info('[VIEW] layer=%s live=%s playback=%s raw_preview=%s cloud=%s',*mode); last_mode=mode
            diag.stage('RENDER','Building HUD / raw preview',detail=True)
            mvp=projection(w/max(1,h),args.fov)@view_matrix(pos,yaw,pitch)
            with capture.lock:epoch=capture.map_epoch;scan=capture.scan_frame;generation=capture.generation
            anchors=replay_anchors.update(state.get('vision_result'),scan,shown[0] if shown is not None else None,
                epoch,generation,args.slam,live,tuple(frame[0] for frame in history)) if state.get('vision_enabled') else ()
            if not state.get('vision_enabled'):replay_anchors.clear()
            state.update(mvp=mvp,ai_scan=args.source=='webcam',vision_anchors=anchors,mouse_grab=grab,history_capacity=history.maxlen)
            overlay=hud.draw(w,h,state)
            if preview:
                # A clearly labelled RGB image, not fabricated depth. Letterbox to preserve aspect.
                rgb=raw[1]; ih,iw=rgb.shape[:2]; scale=min(w/iw,h/ih)
                surface=pygame.surfarray.make_surface(rgb.transpose(1,0,2))
                surface=pygame.transform.smoothscale(surface,(max(1,round(iw*scale)),max(1,round(ih*scale))))
                composite=pygame.Surface((w,h),pygame.SRCALPHA);composite.fill((4,11,19,255))
                composite.blit(surface,((w-surface.get_width())//2,(h-surface.get_height())//2));composite.blit(overlay,(0,0));overlay=composite
            menu.advance(dt)
            if menu.visible:
                visual=dict(layer=('visual','depth','thermal')[layer],particle_style=particle_view.style, depth_colormap=particle_view.depth_colormap, point_size=point_size, particle_density=particle_view.density, particle_drift=particle_view.drift, particle_background=particle_view.background, splash_duration=args.splash_duration)
                menu.draw(overlay,visual,hud)
            diag.stage('RENDER','Drawing / presenting frame',detail=True); render_start=time.monotonic()
            try:
                renderer.draw(mvp,layer,point_size,overlay)
            except Exception:
                if not isinstance(renderer,GLRenderer) or args.opengl:raise
                logging.exception('OpenGL draw failed; switching to software')
                pygame.display.quit();pygame.display.init();pygame.display.set_caption('BRAINDANCE EDITOR // RGB-D')
                renderer=SoftwareRenderer(w,h);renderer.particle_view=particle_view;render_name='SOFTWARE'
                if shown is not None:renderer.upload(shown[2])
                renderer.draw(mvp,layer,point_size,overlay)
            render_count+=1
            diag.update(render_frames=render_count,render_at=time.monotonic(),renderer=render_name,render_ms=round((time.monotonic()-render_start)*1000,1),display_fps=round(clock.get_fps(),1),shown_points=state['points'],depth_colormap=particle_view.depth_colormap,particle_style=particle_view.style,particle_density=state['particle_density'],particle_size=point_size,particle_drift=state['particle_drift'],visible_points=getattr(renderer,'visible_points','not measured'),preview=preview,history=len(history),live=live,capture_paused=capture.pause.is_set(),playing=playing,layer=state['layer'],position=tuple(round(float(v),2) for v in pos),yaw=round(yaw,1),pitch=round(pitch,1),camera_status=capture.camera_status,ai_status=capture.status,error=capture.error or 'none',window=f'{w}x{h}')
            diag.stage('RENDER','Frame presented',detail=True)
            if render_count==1: logging.info('[RENDER] First frame presented successfully')
            if restart is not None and not menu.visible:running=False
    finally:
        diag.stage('APP','Shutting down'); capture.close();pygame.quit(); diag.stage('APP','Shutdown complete')
    return restart

if __name__=='__main__':
    try:main()
    except Exception:
        logging.exception('Fatal application error');raise
