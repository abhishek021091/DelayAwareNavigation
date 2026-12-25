"""Minimal 2-D LiDAR clustering and nearest-neighbor tracking.

No ground truth pedestrian positions. Designed for isolated cylinder targets,
not validated as a robust crowded-scene people detector.
"""
from dataclasses import dataclass
import math
from interface import Pedestrian

@dataclass
class Track:
    identifier: int
    x: float
    y: float
    vx: float
    vy: float
    seen_ns: int


def cluster_centres(ranges, angle_min, angle_increment, *, range_min=.05,
                    range_max=8., jump=.18, min_points=2, max_width=.75):
    groups = []
    group = []
    previous_xy = None
    for i, distance in enumerate(ranges):
        if not math.isfinite(distance) or distance < range_min or distance >= range_max:
            if group:
                groups.append(group)
            group, previous_xy = [], None
            continue
        a = angle_min + i * angle_increment
        xy = (distance * math.cos(a), distance * math.sin(a))
        if group and math.dist(previous_xy, xy) > jump:
            groups.append(group)
            group = []
        group.append(xy)
        previous_xy = xy
    if group:
        groups.append(group)
    centres = []
    for pts in groups:
        if len(pts) < min_points:
            continue
        if math.dist(pts[0], pts[-1]) > max_width:
            continue
        centres.append((sum(p[0] for p in pts)/len(pts),
                        sum(p[1] for p in pts)/len(pts)))
    return centres


class PedestrianTracker:
    def __init__(self, association_radius=.8, stale_seconds=1.0, smooth=.5):
        self.association_radius = association_radius
        self.stale_ns = int(stale_seconds * 1e9)
        self.smooth = smooth
        self.tracks = {}
        self.next_id = 1

    def update(self, stamp_ns, robot_x, robot_y, robot_yaw,
               ranges, angle_min, angle_increment, range_min, range_max):
        centres = cluster_centres(ranges, angle_min, angle_increment,
                                  range_min=range_min, range_max=range_max)
        c, s = math.cos(robot_yaw), math.sin(robot_yaw)
        world = [(robot_x + c*x - s*y, robot_y + s*x + c*y)
                 for x, y in centres]
        available = {tid for tid, tr in self.tracks.items()
                     if 0 <= stamp_ns - tr.seen_ns < self.stale_ns}
        detected = []
        for x, y in world:
            matches = [(math.dist((x,y), (self.tracks[i].x,self.tracks[i].y)), i)
                       for i in available]
            distance, nearest = min(matches, default=(float('inf'), None))
            if nearest is not None and distance < self.association_radius:
                last = self.tracks[nearest]
                dt = (stamp_ns-last.seen_ns)/1e9
                vx = (x-last.x)/dt if dt > .005 else last.vx
                vy = (y-last.y)/dt if dt > .005 else last.vy
                vx = self.smooth*vx+(1-self.smooth)*last.vx
                vy = self.smooth*vy+(1-self.smooth)*last.vy
                self.tracks[nearest] = Track(nearest,x,y,vx,vy,stamp_ns)
                available.remove(nearest)
                detected.append(nearest)
            else:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = Track(tid,x,y,0.,0.,stamp_ns)
                detected.append(tid)
        self.tracks = {tid:tr for tid,tr in self.tracks.items()
                       if 0 <= stamp_ns-tr.seen_ns < self.stale_ns}
        return tuple(Pedestrian(tid, self.tracks[tid].x,self.tracks[tid].y,
                                self.tracks[tid].vx,self.tracks[tid].vy)
                     for tid in detected)
