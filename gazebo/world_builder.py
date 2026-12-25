"""Gazebo-only SDF generator. No dependency on ROS 2 navigation or logger."""
import argparse
import json
from pathlib import Path
from html import escape

ROOT=Path(__file__).resolve().parents[1]


def inertial(mass=1.0):
    return f'<inertial><mass>{mass}</mass><inertia><ixx>.05</ixx><iyy>.05</iyy><izz>.05</izz></inertia></inertial>'


def robot_model():
    # Small differential drive proxy with TurtleBot4-like speed limits, NOT the
    # official TurtleBot4 visual/physical model. Swap the Gazebo adapter later.
    return '''<model name="robot">
      <pose>0 0 0 0 0 0</pose>
      <link name="base_link">
        <pose>0 0 .19 0 0 0</pose>
        <inertial><mass>4</mass><inertia><ixx>.11</ixx><iyy>.11</iyy><izz>.15</izz></inertia></inertial>
        <collision name="body_collision"><geometry><cylinder><radius>.18</radius><length>.17</length></cylinder></geometry></collision>
        <visual name="body_visual"><geometry><cylinder><radius>.18</radius><length>.17</length></cylinder></geometry>
          <material><diffuse>.15 .35 .8 1</diffuse></material></visual>
        <sensor name="lidar" type="gpu_lidar">
          <pose>0 0 .055 0 0 0</pose><topic>/scan</topic><update_rate>10</update_rate>
          <lidar><scan><horizontal><samples>360</samples><resolution>1</resolution><min_angle>-3.14159265</min_angle><max_angle>3.14159265</max_angle></horizontal></scan>
          <range><min>.12</min><max>8</max><resolution>.01</resolution></range></lidar>
          <always_on>true</always_on><visualize>false</visualize>
        </sensor>
      </link>
      <link name="left_wheel">
        <pose>0 .17 .072 -1.5707963 0 0</pose>
        <inertial><mass>.35</mass><inertia><ixx>.002</ixx><iyy>.002</iyy><izz>.002</izz></inertia></inertial>
        <collision name="c"><geometry><cylinder><radius>.07</radius><length>.035</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>.07</radius><length>.035</length></cylinder></geometry></visual>
      </link>
      <link name="right_wheel">
        <pose>0 -.17 .072 -1.5707963 0 0</pose>
        <inertial><mass>.35</mass><inertia><ixx>.002</ixx><iyy>.002</iyy><izz>.002</izz></inertia></inertial>
        <collision name="c"><geometry><cylinder><radius>.07</radius><length>.035</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>.07</radius><length>.035</length></cylinder></geometry></visual>
      </link>
      <joint name="left_wheel_joint" type="revolute"><parent>base_link</parent><child>left_wheel</child><axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis></joint>
      <joint name="right_wheel_joint" type="revolute"><parent>base_link</parent><child>right_wheel</child><axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis></joint>
      <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
        <left_joint>left_wheel_joint</left_joint><right_joint>right_wheel_joint</right_joint>
        <wheel_separation>.34</wheel_separation><wheel_radius>.07</wheel_radius>
        <topic>/cmd_vel</topic><odom_topic>/odom</odom_topic><odom_publish_frequency>50</odom_publish_frequency>
        <max_linear_acceleration>1</max_linear_acceleration><max_angular_acceleration>2</max_angular_acceleration>
        <max_linear_velocity>.28</max_linear_velocity><min_linear_velocity>-.28</min_linear_velocity>
        <max_angular_velocity>1</max_angular_velocity><min_angular_velocity>-1</min_angular_velocity>
      </plugin>
    </model>'''


def pedestrian_model(i, person):
    x,y=float(person['x']),float(person['y'])
    return f'''<model name="ped_{i}">
       <pose>{x} {y} 0 0 0 0</pose>
       <static>false</static><self_collide>false</self_collide>
       <link name="body"><gravity>false</gravity>{inertial(1.0)}
         <collision name="c"><pose>0 0 .32 0 0 0</pose><geometry><cylinder><radius>.23</radius><length>.64</length></cylinder></geometry></collision>
         <visual name="v"><pose>0 0 .32 0 0 0</pose><geometry><cylinder><radius>.23</radius><length>.64</length></cylinder></geometry>
           <material><diffuse>.9 .25 .1 1</diffuse></material></visual>
       </link>
       <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl">
         <topic>/model/ped_{i}/cmd_vel</topic>
       </plugin>
     </model>'''


def build_world(case):
    if not isinstance(case.get('people'),list):
        raise ValueError('Case must define a list of people')
    return f'''<?xml version="1.0"?>
<sdf version="1.9"><world name="latency_world">
  <physics name="default_physics" type="ignored"><max_step_size>.002</max_step_size><real_time_factor>1.0</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
  <gravity>0 0 -9.8</gravity>
  <light name="sun" type="directional"><pose>0 0 8 0 0 0</pose><diffuse>1 1 1 1</diffuse><specular>.1 .1 .1 1</specular><direction>-.2 -.2 -1</direction></light>
  <model name="ground"><static>true</static><link name="link"><collision name="c"><geometry><plane><normal>0 0 1</normal><size>30 30</size></plane></geometry></collision>
  <visual name="v"><geometry><plane><normal>0 0 1</normal><size>30 30</size></plane></geometry><material><diffuse>.75 .75 .75 1</diffuse></material></visual></link></model>
  {robot_model()}
  {''.join(pedestrian_model(i+1,p) for i,p in enumerate(case['people']))}
</world></sdf>'''


def load_case(case_id):
    cases=json.loads((ROOT/'scenarios/cases.json').read_text())
    for case in cases:
        if case['id']==str(case_id).zfill(2):
            return case
    raise KeyError(f'Unknown case {case_id}')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    case=load_case(args.case)
    dest=Path(args.out)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(build_world(case))
    print(f'Created {dest} for {case["name"]}')
