"""Thread-safe stage tracking and periodic terminal/file diagnostics."""
import logging
import threading
import time

class Diagnostics:
    def __init__(self, interval=2.0, verbose=False):
        self.interval=interval; self.verbose=verbose
        self.lock=threading.Lock(); self.stop=threading.Event()
        self.stages={}; self.metrics={}; self.thread=None
        self.started=time.monotonic(); self.previous=None

    def stage(self, component, message, detail=False):
        with self.lock:
            old=self.stages.get(component)
            self.stages[component]=(message,time.monotonic())
        if (not detail and (old is None or old[0]!=message)) or self.verbose:
            logging.info('[%s] %s',component,message)

    def update(self, **values):
        with self.lock: self.metrics.update(values)

    def start(self):
        self.thread=threading.Thread(target=self._run,name='diagnostic-heartbeat',daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.wait(self.interval): self.report()

    def report(self):
        now=time.monotonic()
        with self.lock: stages=dict(self.stages); metrics=dict(self.metrics)
        rates={}
        if self.previous:
            then,old=self.previous
            for key in ('camera_frames','depth_frames','render_frames','vision_frames'):
                if key in metrics and key in old: rates[key.replace('_frames','_fps')]=round((metrics[key]-old[key])/max(.001,now-then),1)
        self.previous=(now,metrics)
        logging.info('[STATUS +%.1fs] %s',now-self.started,' | '.join(f'{name}={msg} ({now-t:.1f}s)' for name,(msg,t) in stages.items()))
        logging.info('[METRICS] %s',' | '.join(f'{k}={v}' for k,v in {**metrics,**rates}.items() if not k.endswith('_at')) or 'No frames yet')
        for key in ('camera_at','depth_at','render_at'):
            if key in ('depth_at','camera_at') and (metrics.get('capture_paused') is True or metrics.get('live') is False or stages.get('AI',('',0))[0]=='Paused / frozen scene'): continue
            if key in metrics and now-metrics[key]>max(5,self.interval*2):
                logging.warning('[%s] No new frame for %.1fs (may be intentional during freeze/playback)',key.removesuffix('_at').upper(),now-metrics[key])

    def close(self):
        self.stop.set()
        if self.thread: self.thread.join(timeout=1)
        self.report()
