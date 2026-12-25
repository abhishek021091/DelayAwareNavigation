"""Real ORCA through Python-RVO2; never substitutes hand-coded avoidance."""
import math
from interface import Velocity, world_velocity_to_twist

class ORCAPolicy:
    def __init__(self, max_speed=.28, max_angular=1., robot_radius=.22):
        try:
            import rvo2
        except ImportError as exc:
            raise RuntimeError('ORCA requires Python-RVO2 (rvo2); no fallback is used') from exc
        self.rvo2 = rvo2
        self.max_speed = max_speed
        self.max_angular = max_angular
        self.robot_radius = robot_radius

    def act(self, obs):
        r = obs.robot
        dx, dy = obs.goal_x-r.x, obs.goal_y-r.y
        d = math.hypot(dx,dy)
        if d < .2:
            return Velocity(0.,0.)
        pref = (self.max_speed * dx/d, self.max_speed * dy/d)
        sim = self.rvo2.PyRVOSimulator(.1, 4., 10, 3., 3.,
                                       self.robot_radius, self.max_speed)
        rid = sim.addAgent((r.x,r.y))
        sim.setAgentVelocity(rid,(r.linear*math.cos(r.yaw),
                                   r.linear*math.sin(r.yaw)))
        sim.setAgentPrefVelocity(rid,pref)
        for human in obs.people:
            hid = sim.addAgent((human.x,human.y), 4., 10, 3.,3.,
                               human.radius,1.2,(human.vx,human.vy))
            sim.setAgentPrefVelocity(hid,(human.vx,human.vy))
        sim.doStep()
        vx,vy=sim.getAgentVelocity(rid)
        return world_velocity_to_twist(vx,vy,r.yaw,self.max_speed,self.max_angular)
