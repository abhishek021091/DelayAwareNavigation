"""CrowdNav++ pretrained/GST inference service (legacy Python environment).

Requires a separately cloned copy of the *official* repo and its two sets of
weights: policy checkpoint and GST prediction model. No fake policy fallback.
This is an experimental external-observation adapter; validate against the
reference test.py before using its output for scientific comparisons.
"""
import argparse
from collections import deque
import importlib
import json
import math
import pickle
import socketserver
import sys
import time
from pathlib import Path

from interface import clamp, world_velocity_to_twist


GOAL_TOLERANCE_M = 0.35


def decode_policy_action(a0, a1, kinematics, yaw, last_speed, v_pref, max_linear=0.28, max_angular=1.0):
    """Translate the action using the SAVED checkpoint kinematics.

    Official SRNN.clip_action: holonomic -> world-frame ActionXY(vx, vy);
    unicycle -> ActionRot(delta_v, delta_heading), fixed dt 0.1 s.
    Return (forward_velocity, yaw_rate, updated_speed).
    """
    if not (math.isfinite(a0) and math.isfinite(a1)):
        raise ValueError("CrowdNav++ produced a non-finite action")
    if kinematics == "holonomic":
        speed = math.hypot(a0, a1)
        if speed > v_pref > 0:
            scale = v_pref / speed
            a0, a1 = a0 * scale, a1 * scale
        twist = world_velocity_to_twist(a0, a1, yaw, max_linear, max_angular)
        return twist.linear, twist.angular, twist.linear
    if kinematics == "unicycle":
        delta_v = clamp(a0, -0.1, 0.087)
        delta_heading = clamp(a1, -0.06, 0.06)
        v = clamp(last_speed + delta_v, 0.0, max_linear)
        w = clamp(delta_heading / 0.1, -max_angular, max_angular)
        return v, w, v
    raise ValueError(f"Unsupported trained CrowdNav++ kinematics: {kinematics}")


def build_model(repository, directory, checkpoint):
    import numpy as np
    import torch
    import gym
    repo=Path(repository).expanduser().resolve()
    sys.path.insert(0,str(repo))
    model_dir=repo/directory
    sys.path.insert(0,str(model_dir))
    model_path=model_dir/'checkpoints'/checkpoint
    if not model_path.is_file():
        raise FileNotFoundError(f'Official pretrained checkpoint not found: {model_path}')
    # Mirror the official test.py saved-model configuration, not the root defaults.
    def module_in_dir(filename):
        import importlib.util
        path=model_dir/filename
        spec=importlib.util.spec_from_file_location('_loaded_'+filename.replace('/','_').replace('.','_'),path)
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    saved_argv=sys.argv[:]
    try:
        sys.argv=['crowdnav_pretrained']
        args=module_in_dir('arguments.py').get_args()
        config=module_in_dir('configs/config.py').Config()
    finally:
        sys.argv=saved_argv
    # Force CPU/one environment on older or graphics-limited hardware.
    args.no_cuda=True
    args.cuda=False
    args.num_processes=1
    config.training.device='cpu'
    if config.sim.predict_method!='inferred':
        raise RuntimeError('The official model must use the GST prediction pipeline')
    hnum=config.sim.human_num+config.sim.human_num_range
    pred_steps=config.sim.predict_steps
    shape={'robot_node':gym.spaces.Box(-np.inf,np.inf,(1,7),dtype=np.float32),
           'temporal_edges':gym.spaces.Box(-np.inf,np.inf,(1,2),dtype=np.float32),
           'spatial_edges':gym.spaces.Box(-np.inf,np.inf,(hnum,2*(1+pred_steps)),dtype=np.float32),
           'visible_masks':gym.spaces.Box(0,1,(hnum,),dtype=np.float32),
           'detected_human_num':gym.spaces.Box(0,np.inf,(1,),dtype=np.float32)}
    from rl.networks.model import Policy
    network=Policy(shape,gym.spaces.Box(-np.inf,np.inf,(2,),dtype=np.float32),
                   base=config.robot.policy,base_kwargs=args)
    state=torch.load(str(model_path),map_location='cpu')
    network.load_state_dict(state,strict=True)
    network.base.nenv=1
    network.eval()

    predictor_path=repo/config.pred.model_dir
    pickle_path=predictor_path/'checkpoint'/'args.pickle'
    if not pickle_path.is_file():
        raise FileNotFoundError(f'Pretrained GST predictor configuration not found: {pickle_path}')
    with pickle_path.open('rb') as f:
        pred_args=pickle.load(f)
    from gst_updated.scripts.wrapper.crowd_nav_interface_parallel import CrowdNavPredInterfaceMultiEnv
    predictor=CrowdNavPredInterfaceMultiEnv(load_path=str(predictor_path),
                                            device=torch.device('cpu'),config=pred_args,num_env=1)
    from gst_updated.src.gumbel_social_transformer.temperature_scheduler import Temp_Scheduler
    _=Temp_Scheduler(pred_args.num_epochs,pred_args.init_temp,pred_args.init_temp,temp_min=.03)
    return network,predictor,args,config,pred_args,hnum,pred_steps


class Inference:
    def __init__(self,repo,model_dir,checkpoint):
        import torch
        self.torch=torch
        (self.policy,self.predictor,self.args,self.config,self.pred_args,
         self.hnum,self.pred_steps)=build_model(repo,model_dir,checkpoint)
        self.kinematics=self.config.action_space.kinematics
        if self.kinematics not in ("holonomic", "unicycle"):
            raise ValueError(f"Unsupported official model kinematics: {self.kinematics}")
        self.reset()

    def reset(self):
        torch=self.torch
        n=self.hnum
        self.traj=deque(maxlen=int(self.pred_args.obs_seq_len))
        self.mask=deque(maxlen=int(self.pred_args.obs_seq_len))
        for _ in range(int(self.pred_args.obs_seq_len)):
            self.traj.append(torch.full((1,n,2),-999.,dtype=torch.float32))
            self.mask.append(torch.zeros((1,n,1),dtype=torch.float32))
        self.hxs={'human_node_rnn':torch.zeros(1,1,self.policy.base.human_node_rnn_size),
                  'human_human_edge_rnn':torch.zeros(1,n+1,self.policy.base.human_human_edge_rnn_size)}
        self.masks=torch.zeros(1,1)
        self.last_speed=0.
        self.slots={}

    def __call__(self,request):
        torch=self.torch
        import numpy as np
        robot=request['robot']
        people=request['people']
        if len(people)>self.hnum:
            raise ValueError('Too many detected people for pretrained network')
        goal=request['goal']
        rx,ry=robot['x'],robot['y']
        theta=robot['yaw']
        rv=robot['linear']
        goal_distance=math.hypot(goal[0]-rx, goal[1]-ry)
        if goal_distance <= GOAL_TOLERANCE_M:
            self.last_speed=0.
            return {'policy':'official_pretrained_crowdnav', 'linear':0., 'angular':0.,
                    'kinematics':self.kinematics, 'raw_action':None,
                    'goal_distance':goal_distance, 'goal_reached':True,
                    'note':'goal tolerance reached; zero velocity'}
        # Preserve stable IDs in GST trajectory buffers; array slot by stable ID.
        # IDs may grow across time; consistently map active IDs to model slots.
        if not hasattr(self,'slots'):
            self.slots={}
        active={p['identifier'] for p in people}
        self.slots={i:slot for i,slot in self.slots.items() if i in active}
        used=set(self.slots.values())
        for person in people:
            ident=person['identifier']
            if ident not in self.slots:
                next_slot=next((v for v in range(self.hnum) if v not in used),None)
                if next_slot is None:
                    raise ValueError('No available GST slot')
                self.slots[ident]=next_slot
                used.add(next_slot)
        absolute=torch.full((1,self.hnum,2),-999.,dtype=torch.float32)
        visibility=torch.zeros((1,self.hnum,1),dtype=torch.float32)
        for p in people:
            slot=self.slots[p['identifier']]
            absolute[0,slot]=torch.tensor([p['x'],p['y']])
            visibility[0,slot,0]=1.
        self.traj.append(absolute)
        self.mask.append(visibility)
        # Same trajectory length / masking concept as the official preprocessing.
        in_traj=torch.stack(list(self.traj)).permute(1,2,0,3)
        in_mask=torch.stack(list(self.mask)).permute(1,2,0,3)
        gst_start_ns = time.perf_counter_ns()
        with torch.no_grad():
            prediction,pred_mask=self.predictor.forward(input_traj=in_traj,input_binary_mask=in_mask)
        gst_forward_ms = (time.perf_counter_ns() - gst_start_ns) / 1e6
        # Prepare policy observation. Future positions are world->robot relative.
        edges=torch.zeros((1,self.hnum,2*(1+self.pred_steps)),dtype=torch.float32)
        present=absolute[0]
        for index in range(self.hnum):
            if visibility[0,index,0]:
                edges[0,index,:2]=present[index]-torch.tensor([rx,ry])
            else:
                edges[0,index,:2]=torch.tensor([15.,15.])
        # Predict shape [1, humans, pred_steps, features] per official wrapper.
        predicted=prediction[:,:,:self.pred_steps,:2].clone()
        predicted-=torch.tensor([rx,ry])
        valid=pred_mask.bool().reshape(1,self.hnum,1).expand(1,self.hnum,self.pred_steps)
        for k in range(self.pred_steps):
            edges[0,:,2+2*k:4+2*k]=torch.where(
                valid[:,:,k].unsqueeze(-1),predicted[:,:,k,:],edges[0,:,0:2])
        sorted_idx=torch.argsort(torch.norm(edges[:,:,:2],dim=-1),dim=1)[0]
        edges=edges[:,sorted_idx,:]
        detected=max(1,len(people))
        network_ob={
            'robot_node':torch.tensor([[[rx,ry,self.config.robot.radius,goal[0],goal[1],
                                         self.config.robot.v_pref,theta]]],dtype=torch.float32),
            'temporal_edges':torch.tensor([[[rv*math.cos(theta),rv*math.sin(theta)]]],dtype=torch.float32),
            'spatial_edges':edges,
            'detected_human_num':torch.tensor([[detected]],dtype=torch.float32),
            'visible_masks':torch.tensor([[1. if i<len(people) else 0. for i in range(self.hnum)]],dtype=torch.float32),
        }
        policy_start_ns = time.perf_counter_ns()
        with torch.no_grad():
            _,action,_,self.hxs=self.policy.act(network_ob,self.hxs,self.masks,deterministic=True)
        policy_forward_ms = (time.perf_counter_ns() - policy_start_ns) / 1e6
        self.masks.fill_(1.)
        raw0,raw1=float(action[0,0]),float(action[0,1])
        linear,angular,self.last_speed=decode_policy_action(
            raw0,raw1,self.kinematics,theta,self.last_speed,
            float(self.config.robot.v_pref))
        return {'policy':'official_pretrained_crowdnav','linear':linear,
                'angular':angular, 'kinematics':self.kinematics,
                'raw_action':[raw0,raw1], 'goal_distance':goal_distance,
                'gst_forward_ms':gst_forward_ms, 'policy_forward_ms':policy_forward_ms,
                'goal_reached':False,
                'note':'model-action kinematics matched to saved config; experimental adapter'}


class InferenceServer(socketserver.TCPServer):
    # Serial execution preserves recurrent policy/GST buffers.
    allow_reuse_address=True


def main():
    p=argparse.ArgumentParser(description='Official CrowdNav++ checkpoint gateway')
    p.add_argument('--repo',required=True,help='Cloned official GitHub repository root')
    p.add_argument('--model-dir',default='trained_models/GST_predictor_rand')
    p.add_argument('--checkpoint',default='41665.pt')
    p.add_argument('--host',default='127.0.0.1')
    p.add_argument('--port',type=int,default=57910)
    args=p.parse_args()
    engine=Inference(args.repo,args.model_dir,args.checkpoint)
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                line=self.rfile.readline(100000)
                request=json.loads(line)
                response=engine(request)
            except Exception as exc:
                response={'error':f'{type(exc).__name__}: {exc}'}
            self.wfile.write((json.dumps(response)+'\n').encode())
    with InferenceServer((args.host,args.port),Handler) as server:
        print(f'Loaded official checkpoint, serving at {args.host}:{args.port}',flush=True)
        server.serve_forever()


if __name__=='__main__':
    main()
