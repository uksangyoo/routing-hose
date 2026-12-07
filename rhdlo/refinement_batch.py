"""Batch independent online mechanics fits without sharing their observations."""
from concurrent.futures import Future
import queue
import threading
import time

import torch

from rhdlo.latent_refinement import refine_latents


class RefinementBatch:
    def __init__(self,dynamics,*,delay=.1,max_worlds=None):
        # refine_latents sums independent per-world objectives, so the batch size only
        # changes memory use, never a world's fit. RHDLO_REFINE_MAX_WORLDS caps the batch.
        import os
        if max_worlds is None:max_worlds=int(os.environ.get('RHDLO_REFINE_MAX_WORLDS','32'))
        self.dynamics=dynamics;self.delay=delay;self.max_worlds=max_worlds
        self.requests=queue.Queue();self.calls=0
        self.thread=threading.Thread(target=self._serve,daemon=True);self.thread.start()

    def fit(self,batch,initial,**options):
        future=Future();self.requests.put((batch,initial,options,future))
        return future.result()

    def close(self):
        self.requests.put(None);self.thread.join()

    def _serve(self):
        while True:
            first=self.requests.get()
            if first is None:return
            requests=[first];deadline=time.monotonic()+self.delay
            while len(requests)<self.max_worlds:
                try:item=self.requests.get(timeout=max(0,deadline-time.monotonic()))
                except queue.Empty:break
                if item is None:self.requests.put(None);break
                requests.append(item)
            try:
                if any(r[2]!=first[2] for r in requests):raise ValueError('Mixed latent optimizer settings')
                keys=('pre','post','action','pegs','peg_mask','node_mask')
                batch={k:torch.cat([r[0][k] for r in requests]) for k in keys}
                z0=torch.cat([r[1] for r in requests])
                rows=torch.cat([torch.full((len(r[0]['pre']),),i,dtype=torch.long,device=z0.device)
                                for i,r in enumerate(requests)])
                refined,info=refine_latents(self.dynamics,batch,z0,rows,**first[2]);self.calls+=1
                for i,r in enumerate(requests):
                    own={k:([v[i]] if isinstance(v,list) else v) for k,v in info.items()}
                    r[3].set_result((refined[i:i+1].clone(),own))
            except BaseException as exc:
                for r in requests:
                    if not r[3].done():r[3].set_exception(exc)
