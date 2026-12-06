"""Independent webcam capture and AI inference threads. No cloud inference."""
import threading, time, logging, sys, copy, gc
from contextlib import nullcontext
import cv2
import numpy as np
from geometry import backproject, relative_to_distance, metric_distance, demo_frame

from depth_models import load_backend, resolve_device, METRIC_MODELS
from onnx_depth import ONNX_MODELS, load_onnx, DepthStabilizer

class Capture:
    def __init__(self,args,diag=None):
        self.diag=diag; self.depth_count=0; self.args=args; self.lock=threading.Lock(); self.stop=threading.Event(); self.pause=threading.Event()
        self.generation=0; self.resume_after=0; self.frame=None; self.latest=None; self.seq=0; self.status='INITIALIZING'; self.camera_status='WAITING'; self.error=''; self.device='--'; self.ms=0; self.threads=[]; self.mapper=None; self.slam_status='WAITING FOR RGB-D'; self.slam_view=None; self.map_reset=threading.Event()
        self.depth_config=copy.copy(args); self.depth_request=None; self.depth_revision=0; self.depth_busy=False; self.depth_result=None; self.depth_labels={}
        self.vision=None; self.scan_frame=None; self.map_epoch=0
    def stage(self, component, message, detail=False):
        if self.diag: self.diag.stage(component,message,detail)
    def metrics(self, **values):
        if self.diag: self.diag.update(**values)
    def set_paused(self, paused):
        # Invalidate any camera read or inference already in flight, including rapid F toggles.
        with self.lock:
            if self.pause.is_set()==paused: return
            self.generation+=1
            if paused: self.pause.set()
            else:
                self.resume_after=self.seq
                self.pause.clear()
        self.metrics(capture_paused=paused)
        self.stage('CAPTURE','PAUSED / display frozen' if paused else 'LIVE / waiting for fresh frame')
    def publish_rgb(self, rgb, generation):
        with self.lock:
            if self.pause.is_set() or generation!=self.generation:return False
            self.seq+=1; self.frame=(self.seq,rgb)
            return True
    def publish_depth(self, seq, points, generation, model=None, scan=None):
        with self.lock:
            if self.pause.is_set() or generation!=self.generation or seq<=self.resume_after:return False
            self.latest=(seq,time.monotonic(),points)
            if scan is not None:self.scan_frame=scan
            if model is not None:
                self.depth_labels[seq]=model
                if len(self.depth_labels)>512:self.depth_labels.pop(next(iter(self.depth_labels)))
            return True
    def request_depth(self, args):
        """Request a replacement on the owning inference thread, not the SDL thread."""
        if getattr(self.args,'source','webcam')!='webcam' or getattr(self.args,'demo',False) or getattr(self.args,'camera_only',False):
            raise ValueError('Hot swapping requires active webcam or video AI depth.')
        with self.lock:
            if self.depth_busy:raise ValueError('A depth model switch is already in progress.')
            self.depth_revision+=1; self.depth_request=copy.copy(args); self.depth_busy=True
            self.generation+=1; self.resume_after=self.seq; self.depth_result=None
        self.stage('AI','HOT SWAP QUEUED / '+args.model)
    def take_depth_result(self):
        with self.lock:
            result=self.depth_result;self.depth_result=None;return result
    def start_vision(self):
        from vision import VisionWorker
        self.vision=VisionWorker(self);self.vision.configure(self.args);self.vision.start()
    def start(self):
        if self.args.demo:
            self.stage('CAMERA','Demo mode / no physical camera'); self.stage('AI','Demo mode / no model'); rgb,z=demo_frame(); self.latest=(0,time.monotonic(),backproject(rgb,z,self.args.fov,self.args.stride)); self.status='SYNTHETIC TEST SCENE'; self.camera_status='DEMO / NO CAMERA'; return
        self.start_vision()
        if getattr(self.args,'source','webcam')=='stereo':
            t=threading.Thread(target=self.stereo_loop,name='STEREO',daemon=True);self.threads.append(t);t.start();return
        if getattr(self.args,'source','webcam')=='kinect':
            t=threading.Thread(target=self.kinect_loop,name='KINECT',daemon=True);self.threads.append(t);t.start();return
        if getattr(self.args,'camera_only',False):
            self.status='CAMERA ONLY / AI DISABLED'; self.stage('AI',self.status)
        workers=[('CAMERA',self.camera_loop)]
        if not getattr(self.args,'camera_only',False): workers.append(('AI',self.inference_loop))
        for name,target in workers:
            t=threading.Thread(target=target,name=name,daemon=True); self.stage(name,'Thread starting'); self.threads.append(t); t.start()
    def publish_rgbd(self, rgb, points, generation, depth=None,k=None):
        # Publish a coherent color/depth pair under one lock; F cannot split it.
        with self.lock:
            if self.pause.is_set() or generation!=self.generation:return False
            self.seq+=1;self.frame=(self.seq,rgb)
            self.latest=(self.seq,time.monotonic(),points)
            if depth is not None:self.scan_frame=self.make_scan(self.seq,rgb,depth,k,np.eye(4),generation,True,False)
            return True
    def request_map_reset(self):
        with self.lock:
            self.generation+=1;self.resume_after=self.seq;self.latest=None;self.frame=None;self.slam_view=None;self.scan_frame=None;self.map_epoch+=1;self.map_reset.set()
        self.slam_status='RESET REQUESTED';self.stage('SLAM',self.slam_status)

    def make_scan(self,seq,rgb,depth,k,pose,generation,metric,mapped):
        from scanner import ScanFrame
        return ScanFrame(seq,rgb,depth,k.copy(),pose.copy(),generation,self.map_epoch,metric,mapped)

    def slam_rgbd(self,rgb,depth,k,near,far,generation,seq=None,ai_depth=False,metric=True):
        from slam import Mapper, virtual_view
        def accepted():
            with self.lock:return not self.pause.is_set() and generation==self.generation and not self.stop.is_set()
        if not accepted():return False
        # Reset belongs to the capture worker; no map object is shared with the UI.
        with self.lock:
            if generation!=self.generation or self.pause.is_set():return False
            reset=self.map_reset.is_set()
            if reset:self.map_reset.clear()
        if self.mapper is None or reset:
            self.mapper=Mapper(self.args,k,near,far,ai_depth=ai_depth,metric=metric)
            self.stage('SLAM','New map / '+self.args.slam_fusion.upper()+' / CPU tracking')
        if seq is None:
            if not self.publish_rgb(rgb,generation):return False
            seq=self.seq
        start=time.monotonic()
        self.stage('SLAM','Tracking and map fusion',detail=True)
        points,changed=self.mapper.process(rgb,depth,accept=accepted)
        with self.lock:
            if self.pause.is_set() or generation!=self.generation:return False
            if self.mapper.tracker.last is not None:self.slam_view=virtual_view(self.mapper.pose)
            if self.mapper.last_accepted:
                self.scan_frame=self.make_scan(seq,rgb,self.mapper.last_depth,k,self.mapper.pose,generation,metric,True)
            else:self.scan_frame=None
            if changed:self.latest=(seq,time.monotonic(),points)
        self.slam_status=self.mapper.status;self.status='SLAM / '+self.slam_status
        self.stage('SLAM',self.slam_status)
        self.metrics(**self.mapper.metrics(),slam_ms=round((time.monotonic()-start)*1000,1))
        if changed:
            self.depth_count+=1
            self.metrics(depth_frames=self.depth_count,depth_at=time.monotonic(),depth_seq=seq,cloud_points=len(points))
        return True

    def stereo_loop(self):
        from stereo_source import StereoDepth
        cams=[]
        try:
            self.status='LOADING STEREO CALIBRATION';self.device='CPU / STEREO'
            self.stage('AI','Disabled / geometric stereo depth')
            self.metrics(source='stereo',model=self.args.stereo_algorithm,device=self.device,depth_units='meters',inference_ms=0)
            stereo=StereoDepth(self.args.stereo_calibration,self.args.stereo_algorithm,self.args.stereo_disparities)
            backend={'auto':cv2.CAP_ANY,'dshow':cv2.CAP_DSHOW,'msmf':cv2.CAP_MSMF,'v4l2':cv2.CAP_V4L2,'avfoundation':cv2.CAP_AVFOUNDATION}[self.args.backend]
            for index in (self.args.camera,self.args.right_camera):
                self.stage('STEREO',f'Opening camera {index}');cap=cv2.VideoCapture(index,backend);cams.append(cap)
                if not cap.isOpened():raise RuntimeError(f'Cannot open stereo camera {index}')
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,stereo.size[0]);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,stereo.size[1]);cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
            self.camera_status='STEREO CONNECTED';self.status='STEREO DEPTH ACTIVE'
            while not self.stop.is_set():
                start=time.monotonic()
                with self.lock:generation=self.generation;paused=self.pause.is_set()
                if not all([c.grab() for c in cams]):raise RuntimeError('Stereo camera grab failed')
                pair=[c.retrieve() for c in cams]
                if not all(ok and im is not None for ok,im in pair):raise RuntimeError('Stereo camera retrieve failed')
                if paused:continue
                left,right=[im for ok,im in pair]
                if self.args.camera_only:
                    rgb=cv2.cvtColor(left,cv2.COLOR_BGR2RGB);self.publish_rgb(rgb,generation)
                elif getattr(self.args,'slam',False):
                    rgb,xyz,disparity=stereo.rgbd(left,right)
                    z=np.where((disparity>0)&np.isfinite(xyz[:,:,2]),xyz[:,:,2],0)
                    if not self.slam_rgbd(rgb,z,stereo.k,self.args.metric_near,self.args.metric_far,generation):continue
                else:
                    from stereo_source import disparity_cloud
                    rgb,xyz,disparity=stereo.rgbd(left,right)
                    points=disparity_cloud(rgb,xyz,disparity,self.args.stride,self.args.metric_near,self.args.metric_far)
                    z=metric_distance(np.where(disparity>0,xyz[:,:,2],0),self.args.metric_near,self.args.metric_far)
                    if not self.publish_rgbd(rgb,points,generation,z,stereo.k):continue
                    self.depth_count+=1;z=points[:,6]
                    self.metrics(depth_frames=self.depth_count,depth_at=time.monotonic(),depth_seq=self.seq,cloud_points=len(points),depth_range=f'{z.min():.3f}..{z.max():.3f} m' if z.size else 'no valid depth')
                self.ms=(time.monotonic()-start)*1000
                self.metrics(camera_frames=self.seq,camera_at=time.monotonic(),rgb_shape=str(rgb.shape),stereo_total_ms=round(self.ms,1))
                self.stage('STEREO','RGB only' if self.args.camera_only else self.slam_status if getattr(self.args,'slam',False) else 'Depth active')
                self.stop.wait(max(0,1/self.args.depth_fps-(time.monotonic()-start)))
        except Exception as exc:
            self.status=self.camera_status='STEREO ERROR';self.error=str(exc);self.stage('STEREO','ERROR');logging.exception('Stereo capture failure')
        finally:
            for c in cams:c.release()

    def kinect_loop(self):
        from kinect_source import KinectV1, measured_cloud
        sensor=None
        try:
            self.device='SENSOR';self.status='NATIVE DEPTH / AI DISABLED';self.camera_status='OPENING KINECT V1'
            self.stage('AI','Disabled / Kinect supplies measured depth');self.stage('KINECT','Loading native libfreenect driver')
            self.metrics(device='KINECT V1',model='none / hardware depth',source='kinect',depth_units='meters',inference_ms=0)
            sensor=KinectV1(self.args.kinect_index,self.args.kinect_library)
            self.stage('KINECT','Waiting for RGB and registered depth (640x480)')
            camera_only=getattr(self.args,'camera_only',False)
            if camera_only:self.status='CAMERA ONLY / NATIVE RGB'
            while not self.stop.is_set():
                start=time.monotonic()
                with self.lock:generation=self.generation;paused=self.pause.is_set()
                # Keep draining the sensor while paused; discard old frames.
                if camera_only:rgb,rgb_ts=sensor.read_rgb();depth=None;depth_ts=None
                else:rgb,depth,rgb_ts,depth_ts=sensor.read_pair()
                read_ms=(time.monotonic()-start)*1000
                self.camera_status='KINECT V1 CONNECTED'
                if paused:continue
                cloud_start=time.monotonic()
                if camera_only:
                    if not self.publish_rgb(rgb,generation):continue
                elif getattr(self.args,'slam',False):
                    from slam import load_intrinsics
                    if self.mapper is None:
                        k=load_intrinsics(self.args.slam_intrinsics,depth.shape,self.args.fov)
                        logging.info('[SLAM] %s RGB-D intrinsics: %s','CALIBRATED' if self.args.slam_intrinsics else 'APPROXIMATE',k)
                    else:k=self.mapper.k
                    # libfreenect registered depth, millimeters -> meters.
                    if not self.slam_rgbd(rgb,depth.astype(np.float32)*.001,k,self.args.kinect_near,self.args.kinect_far,generation):continue
                else:
                    points,valid=measured_cloud(rgb,depth,self.args.cloud_width,self.args.fov,self.args.stride,self.args.kinect_near,self.args.kinect_far)
                    from slam import camera_matrix
                    z=metric_distance(depth.astype(np.float32)*.001,self.args.kinect_near,self.args.kinect_far)
                    if not self.publish_rgbd(rgb,points,generation,z,camera_matrix(rgb.shape[1],rgb.shape[0],self.args.fov)):continue
                    self.depth_count+=1
                    self.status='MEASURED DEPTH ACTIVE' if len(points) else 'NO VALID DEPTH / CHECK RANGE'
                    self.metrics(depth_frames=self.depth_count,depth_at=time.monotonic(),depth_seq=self.seq,cloud_points=len(points),cloud_ms=round((time.monotonic()-cloud_start)*1000,1),depth_range=f'{valid.min():.3f}..{valid.max():.3f} m' if valid.size else 'none',depth_valid=int(valid.size),depth_valid_pct=round(100*valid.size/(min(self.args.cloud_width,640)*max(1,round(480*min(self.args.cloud_width,640)/640))),1),kinect_depth_timestamp=depth_ts)
                self.ms=(time.monotonic()-start)*1000
                self.metrics(camera_frames=self.seq,camera_at=time.monotonic(),camera_read_ms=round(read_ms,1),rgb_shape=str(rgb.shape),kinect_rgb_timestamp=rgb_ts)
                if self.seq==1 or self.seq%30==0 or (self.diag and self.diag.verbose):
                    self.metrics(rgb_mean=round(float(rgb.mean()),2),rgb_std=round(float(rgb.std()),2))
                self.stage('KINECT',self.status)
                if self.diag and self.diag.verbose:logging.info('[KINECT] Frame %d: RGB timestamp=%s depth timestamp=%s, total %.1f ms',self.seq,rgb_ts,depth_ts,self.ms)
                self.stop.wait(max(0,1/self.args.depth_fps-(time.monotonic()-start)))
        except Exception as exc:
            self.status='KINECT ERROR';self.camera_status='KINECT ERROR';self.error=str(exc);self.stage('KINECT','ERROR');logging.exception('Kinect capture failure')
        finally:
            if sensor is not None:
                try:sensor.close()
                except Exception:logging.exception('Kinect shutdown failure')
            self.stage('KINECT','Released input' if self.stop.is_set() else self.camera_status)
    def camera_loop(self):
        source=self.args.video if self.args.video else self.args.camera
        cap=None
        try:
            backend=getattr(self.args,'backend','auto')
            backends={'auto':cv2.CAP_ANY,'dshow':cv2.CAP_DSHOW,'msmf':cv2.CAP_MSMF,'v4l2':cv2.CAP_V4L2,'avfoundation':cv2.CAP_AVFOUNDATION}
            order=['auto'] if self.args.video else ([backend] if backend!='auto' else (['dshow','msmf','auto'] if sys.platform=='win32' else ['auto']))
            first=None
            for name in order:
                if self.stop.is_set():return
                self.camera_status=f'OPENING CAMERA / {name.upper()}'
                self.stage('CAMERA',f'Opening input {source} via {name}'); logging.info('Opening input %s via %s',source,name)
                cap=cv2.VideoCapture(source,backends[name])
                logging.info('[CAMERA] Backend %s opened=%s',name,cap.isOpened())
                if cap.isOpened():
                    if not self.args.video:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH,self.args.width);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,self.args.height)
                    self.stage('CAMERA',f'Waiting for first frame via {name}')
                    for attempt in range(5):
                        ok,bgr=cap.read()
                        if ok and bgr is not None and bgr.size:
                            first=bgr;break
                        logging.warning('[CAMERA] Initial read failed: attempt %d/5',attempt+1)
                        if self.stop.wait(.05):return
                    if first is not None:
                        logging.info('Camera first frame: %s via %s; mean brightness %.1f',first.shape,name,float(first.mean()));break
                cap.release();cap=None
            if first is None:raise RuntimeError(f'Cannot read input {source}. Check camera permission, index (--camera 1), or close other camera apps.')
            if not self.args.video:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,self.args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,self.args.height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
            fps=cap.get(cv2.CAP_PROP_FPS); period=1/fps if 1<fps<120 else 1/30
            self.camera_status='VIDEO INPUT' if self.args.video else 'CAMERA CONNECTED'
            self.stage('CAMERA',self.camera_status); logging.info('[CAMERA] Negotiated resolution=%sx%s reported FPS=%.2f backend=%s',cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT),fps,cap.getBackendName())
            failures=0
            while not self.stop.is_set():
                with self.lock: generation=self.generation; paused=self.pause.is_set()
                if paused and self.args.video:
                    self.stop.wait(.025);continue
                start=time.monotonic()
                if first is not None:ok,bgr=True,first;first=None
                else:ok,bgr=cap.read()
                if not ok or bgr is None or not bgr.size:
                    if self.args.video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES,0); self.stop.wait(.05); continue
                    failures+=1
                    if failures==1 or failures%5==0: logging.warning('[CAMERA] Consecutive read failures: %d',failures)
                    if failures>25: raise RuntimeError('Camera stopped returning frames')
                    self.stop.wait(.05); continue
                failures=0
                # Drain physical camera buffers during pause, but never publish frames.
                if paused:continue
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                h,w=rgb.shape[:2]; scale=min(1,self.args.cloud_width/w)
                if scale<1: rgb=cv2.resize(rgb,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
                if not self.publish_rgb(rgb,generation):continue
                if self.seq==self.resume_after+1:self.stage('CAPTURE','LIVE / publishing camera frames')
                self.metrics(camera_frames=self.seq,camera_at=time.monotonic(),rgb_shape=str(rgb.shape),camera_read_ms=round((time.monotonic()-start)*1000,1))
                if self.seq==1 or self.seq%30==0 or (self.diag and self.diag.verbose):
                    brightness=float(rgb.mean()); spread=float(rgb.std()); self.metrics(rgb_mean=round(brightness,2),rgb_std=round(spread,2))
                    if self.seq==1 or self.seq%300==0:
                        if brightness<3: logging.warning('[CAMERA] Frames are nearly black (mean %.2f)',brightness)
                if self.diag and self.diag.verbose: logging.info('[CAMERA] Frame %d shape=%s',self.seq,rgb.shape)
                if self.args.video: self.stop.wait(max(0,period-(time.monotonic()-start)))
        except Exception as exc:
            self.stage('CAMERA','ERROR'); self.camera_status='CAMERA ERROR'; self.error=str(exc); logging.exception('Camera failure')
        finally:
            if cap is not None: cap.release()
            self.stage('CAMERA','Released input' if self.stop.is_set() else self.camera_status)
    def inference_loop(self):
        # Exactly one owning worker. Drop old model before allocating a replacement;
        # a failed switch reloads the last working model, never exits the app.
        config=copy.copy(self.depth_config); revision=0; fallback=None; failure=''
        while not self.stop.is_set():
            with self.lock:
                if self.depth_request is not None:
                    fallback=copy.copy(self.depth_config);config=self.depth_request
                    self.depth_request=None;revision=self.depth_revision;failure=''
            try:
                self._inference_session(config,revision,failure)
            except Exception as exc:
                message=f'{type(exc).__name__}: {exc}'
                logging.exception('Depth inference failure')
                with self.lock: pending=self.depth_request is not None; switching=self.depth_busy
                if not pending and switching and fallback is not None and not failure:
                    failure=f'Swap failed ({config.model}): {message}. Restoring {fallback.model}.'
                    self.status='RESTORING PREVIOUS MODEL';self.error=failure;self.stage('AI',failure)
                    config=fallback; fallback=None
                elif not pending:
                    self.status='INFERENCE ERROR';self.error=message if not failure else failure+' Restore failed: '+message;self.stage('AI','ERROR')
                    with self.lock:
                        if self.depth_busy:
                            self.depth_result=(copy.copy(self.depth_config),self.error);self.depth_busy=False
                    # Remain available for another settings change after an error.
                    while not self.stop.is_set() and revision==self.depth_revision:self.stop.wait(.05)
            finally:
                gc.collect()
                torch=sys.modules.get('torch')
                try:
                    if torch is not None and torch.cuda.is_available():torch.cuda.empty_cache()
                except Exception:logging.debug('GPU cache release unavailable',exc_info=True)
    def _inference_session(self,args,revision,failure):
        name=args.model; onnx=name in ONNX_MODELS
        stabilizer=DepthStabilizer(getattr(args,'depth_smoothing',0.))
        if onnx:
            self.status='LOADING ONNX / CPU MODEL';self.stage('AI',self.status)
            device='cpu'; precision='fp32'; self.device='ONNX CPU'
            self.metrics(device='ONNX CPU',model=name,infer_size=args.infer_size,precision='quantized graph' if name!='fastdepth' else 'fp32',gpu_backend='not required')
            prepare,predict=load_onnx(args,lambda msg:self.stage('AI',msg))
        else:
            self.status='LOADING PYTORCH / DEPTH LIBRARIES'; self.stage('AI',self.status); import torch
            logging.info('[AI] PyTorch %s CUDA build=%s HIP build=%s CUDA available=%s',torch.__version__,torch.version.cuda,torch.version.hip,torch.cuda.is_available())
            device=resolve_device(torch,args.device)
            name=args.model; self.device=device.upper(); self.metrics(device=device,model=name,infer_size=args.infer_size)
            precision=getattr(args,'precision','fp32')
            if device=='cuda':
                from gpu_check import probe
                index=getattr(args,'gpu_index',0)
                torch.cuda.set_device(index)
                prop=torch.cuda.get_device_properties(index)
                backend='ROCm/HIP' if torch.version.hip else 'CUDA'
                logging.info('[AI] GPU %s: %s | %s | VRAM %.2f GiB',index,prop.name,backend,prop.total_memory/2**30)
                self.stage('AI','Testing actual GPU matrix and convolution operations')
                probe_ms=probe(torch,'cuda',index)
                logging.info('[AI] GPU compute probe PASS: %.2f ms/iteration',probe_ms)
                self.metrics(gpu_name=prop.name,gpu_backend=backend,gpu_probe_ms=round(probe_ms,2))
            elif args.device=='auto' and device=='cpu':
                logging.warning('[AI] AUTO selected CPU: no CUDA/ROCm or MPS device available in this PyTorch environment')
            if precision!='fp32' and device!='cuda':raise RuntimeError('Mixed precision option currently requires CUDA/ROCm; use --precision fp32')
            if precision=='bf16' and not torch.cuda.is_bf16_supported():raise RuntimeError('This GPU does not report BF16 support')
            self.metrics(precision=precision)
            logging.info('[AI] Selected device=%s precision=%s',device,precision)
            self.status='DOWNLOADING / LOADING MODEL'
            prepare,predict=load_backend(args,torch,device,lambda msg:self.stage('AI',msg))
        with self.lock:
            if revision!=self.depth_revision:return
            if getattr(self.args,'slam',False) and self.depth_busy and not failure and any(getattr(args,k)!=getattr(self.depth_config,k) for k in ('model','infer_size','onnx_model_path')):
                # Different model geometry must not contaminate an existing map.
                self.map_reset.set();self.map_epoch+=1;self.scan_frame=None;self.slam_view=None;self.latest=None
                self.slam_status='MODEL CHANGED / NEW MAP'
            self.depth_config=copy.copy(args)
            if self.depth_busy:
                self.depth_result=(copy.copy(args),failure)
                self.depth_busy=False
        self.error=failure or '';self.status='MODEL READY'; self.stage('AI',self.status); last=-1
        while not self.stop.is_set() and revision==self.depth_revision:
            if self.pause.is_set():
                if last!=-2: self.stage('AI','Paused / frozen scene'); last=-2
                self.stop.wait(.04); continue
            with self.lock:
                if revision!=self.depth_revision:return
                frame=self.frame; generation=self.generation; resume_after=self.resume_after
            if frame is None or frame[0]==last or frame[0]<=resume_after:
                if frame is None and last==-1: self.stage('AI','Waiting for camera frame'); last=-3
                self.stop.wait(.025); continue
            seq,rgb=frame; last=seq; start=time.monotonic()
            self.stage('AI',f'Preprocessing frame {seq}',detail=True)
            with (nullcontext() if onnx else torch.inference_mode()):inputs=prepare(rgb)
            if device=='cuda':
                torch.cuda.synchronize()
                if self.depth_count==0:
                    sample=inputs.get('pixel_values') if isinstance(inputs,dict) else inputs
                    logging.info('[AI] First model input device=%s dtype=%s shape=%s',sample.device,sample.dtype,tuple(sample.shape))
            prep_ms=(time.monotonic()-start)*1000
            self.stage('AI',f'Running {name} depth inference frame {seq}',detail=True)
            infer_start=time.monotonic()
            ctx=torch.autocast(device_type='cuda',dtype=torch.float16 if precision=='fp16' else torch.bfloat16) if precision!='fp32' else nullcontext()
            with (nullcontext() if onnx else torch.inference_mode()),ctx:pred=predict(inputs,rgb.shape[:2])
            if device=='cuda':torch.cuda.synchronize()
            infer_ms=(time.monotonic()-infer_start)*1000; cloud_start=time.monotonic()
            self.stage('AI',f'Backprojecting frame {seq}',detail=True)
            metric=name in METRIC_MODELS
            z=metric_distance(pred,getattr(args,'metric_near',.15),getattr(args,'metric_far',20.)) if metric else relative_to_distance(pred)
            if onnx:z=np.where(np.isfinite(pred),z,0).astype(np.float32)
            z=stabilizer.apply(rgb,z,generation)
            fov=args.fov
            estimated_fov=getattr(predict,'fov',None)
            if not getattr(args,'fov_explicit',False) and estimated_fov is not None and 15<estimated_fov<150:fov=estimated_fov
            from slam import camera_matrix
            # Use fixed intrinsics for mapping, not per-frame estimated focal lengths.
            k=camera_matrix(rgb.shape[1],rgb.shape[0],args.fov if getattr(args,'slam',False) else fov)
            valid=z[z>0]
            if getattr(args,'slam',False):
                if not self.slam_rgbd(rgb,z,k,args.metric_near if metric else .15,args.metric_far if metric else 20.,generation,seq=seq,ai_depth=True,metric=metric):continue
                points=self.mapper.points
            else:
                points=backproject(rgb,z,fov,args.stride)
                scan=self.make_scan(seq,rgb,z,k,np.eye(4),generation,metric,False)
                if not self.publish_depth(seq,points,generation,name,scan):continue
                self.depth_count+=1
            self.metrics(depth_frames=self.depth_count,depth_at=time.monotonic(),depth_seq=seq,preprocess_ms=round(prep_ms,1),inference_ms=round(infer_ms,1),cloud_ms=round((time.monotonic()-cloud_start)*1000,1),cloud_points=len(points),depth_range=f'{valid.min():.3f}..{valid.max():.3f} '+('estimated meters' if metric else 'relative units') if valid.size else 'no valid depth',depth_units='estimated meters' if metric else 'relative',projection_fov=round(fov,2),depth_raw_std=round(float(np.nanstd(pred)),5),depth_finite=int(np.isfinite(pred).sum()))
            if device=='cuda' and (self.depth_count==1 or self.depth_count%30==0):
                self.metrics(gpu_allocated_MiB=round(torch.cuda.memory_allocated()/2**20,1),gpu_reserved_MiB=round(torch.cuda.memory_reserved()/2**20,1))
            self.ms=(time.monotonic()-start)*1000
            self.stage('AI','Depth frame published',detail=True)
            if not getattr(args,'slam',False) and self.status!='DEPTH RECONSTRUCTION ACTIVE':logging.info('First depth frame: %d points in %.0f ms',len(points),self.ms)
            if not getattr(args,'slam',False):self.status='DEPTH RECONSTRUCTION ACTIVE'
            self.stop.wait(max(0,1/args.depth_fps-(time.monotonic()-start)))
    def close(self):
        self.stop.set()
        if self.vision is not None:self.vision.close()
        for t in self.threads:
            t.join(timeout=.5); logging.info('[THREAD] %s alive=%s after shutdown request',t.name,t.is_alive())
