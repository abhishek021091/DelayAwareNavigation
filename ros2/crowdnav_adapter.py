"""External pretrained CrowdNav++ inference gateway.

The official model is provided separately by its authors. This adapter requires
an actual compatible inference service; it does NOT fabricate model actions.
The service request includes tracked positions, velocities and robot goal.
Do not treat results as paper-reproduction unless official GST predictor and
preprocessing have been validated against the reference implementation.
"""
import json
import math
import socket
from interface import Velocity, clamp

class CrowdNavPolicy:
    def __init__(self, endpoint='127.0.0.1:57910', max_speed=.28,
                 max_angular=1.0, timeout=2.0):
        host,port=endpoint.rsplit(':',1)
        self.host,self.port=host,int(port)
        self.timeout=timeout
        self.max_speed=max_speed
        self.max_angular=max_angular
        self.last_diagnostic=""
        self.last_timings={}

    def act(self, observation):
        self.last_timings={}
        robot=observation.robot
        packet={'robot':robot.__dict__, 'people':[p.__dict__ for p in observation.people],
                'goal':[observation.goal_x,observation.goal_y],
                'stamp_ns':observation.stamp_ns}
        try:
            with socket.create_connection((self.host,self.port),timeout=self.timeout) as conn:
                conn.settimeout(self.timeout)
                conn.sendall((json.dumps(packet)+'\n').encode())
                response=b''
                while not response.endswith(b'\n') and len(response)<100000:
                    chunk=conn.recv(4096)
                    if not chunk:break
                    response+=chunk
        except OSError as exc:
            raise RuntimeError('CrowdNav++ inference service unavailable; no fallback') from exc
        if not response.endswith(b'\n'):
            raise RuntimeError('Incomplete CrowdNav++ inference response')
        data=json.loads(response)
        if 'error' in data:
            raise RuntimeError(f"CrowdNav++ inference rejected request: {data['error']}")
        if data.get('policy')!='official_pretrained_crowdnav':
            raise RuntimeError('Refusing unverified CrowdNav++ policy response')
        # Durations measured in the inference process (not cross-process
        # timestamps). The two stages exclude RPC/serialization overhead.
        for name in ('gst_forward_ms', 'policy_forward_ms'):
            if data.get(name) is not None:
                duration=float(data[name])
                if not math.isfinite(duration) or duration < 0:
                    raise RuntimeError(f'Invalid server inference duration: {name}')
                self.last_timings[name]=duration
        raw = data.get('raw_action')
        self.last_diagnostic = (
            f"kinematics={data.get('kinematics','unknown')} "
            f"raw_action={raw} goal_distance={data.get('goal_distance','unknown')} "
            f"goal_reached={data.get('goal_reached',False)}"
        )
        return Velocity(clamp(float(data['linear']),0.,self.max_speed),
                        clamp(float(data['angular']),-self.max_angular,self.max_angular))
