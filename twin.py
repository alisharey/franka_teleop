"""The MuJoCo digital twin of the lab's cup scene (scene.json, from the Isaac twin of the digital-twin branch):
MuJoCo Menagerie's Franka Panda with its hand (assets/franka_emika_panda) at the world origin (= the robot base, libfranka O),
the table (its top textured from the real camera), the red, blue and black cups (tapered, as measured), and the two
cameras of the real setup: the static one (calibrated, leveled) and the wrist one on the hand (hand-eye calibration),
with a D435-sized box where it sits.

    model, info = build()        # info: TCP site, camera, joint / actuator names
"""
import json
import math
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PANDA = HERE / 'assets' / 'franka_emika_panda' / 'panda.xml'
TCP_OFFSET_M = 0.1034       # libfranka's O_T_EE for the Franka Hand: the hand frame moved along its z (between the fingertips)


def quat_of(R):
    """MuJoCo quaternion (w, x, y, z) of a rotation matrix."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return q


def camera_pose(T_cv):
    """A MuJoCo camera's position and quaternion from an OpenCV camera pose (x right, y down, z forward); MuJoCo's
    camera looks along its -z with +y up."""
    T = np.asarray(T_cv, float)
    return T[:3, 3], quat_of(T[:3, :3] @ np.diag([1.0, -1.0, -1.0]))


def fovy_deg(K, height):
    return math.degrees(2 * math.atan(height / 2 / K[1][1]))


def cone_vertices(r_bottom, r_top, height, n=32):
    """A tapered cup as a solid (MuJoCo takes the convex hull of these points); origin at the bottom's centre."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    bottom = np.c_[r_bottom * np.cos(a), r_bottom * np.sin(a), np.zeros(n)]
    top = np.c_[r_top * np.cos(a), r_top * np.sin(a), np.full(n, height)]
    return np.r_[bottom, top]


def build(scene_file=HERE / 'scene.json'):
    if not PANDA.exists():
        raise FileNotFoundError(f'{PANDA} is missing (assets/franka_emika_panda is part of this branch)')
    scene = json.loads(Path(scene_file).read_text())
    spec = mujoco.MjSpec.from_file(str(PANDA))
    spec.modelname = 'franka_cup_twin'
    spec.option.timestep = 0.002
    world = spec.worldbody

    # robot: the TCP (libfranka O_T_EE) and the wrist camera on the hand
    hand = spec.body('hand')
    hand.add_site(name='tcp', pos=[0, 0, TCP_OFFSET_M], size=[0.006, 0, 0], rgba=[0, 1, 0, 0.6], group=4)
    wc = scene['wrist_camera']
    T_hand_ee = np.eye(4)
    T_hand_ee[2, 3] = TCP_OFFSET_M
    T_hand_cam = T_hand_ee @ np.asarray(wc['T_ee_cam'])
    pos, quat = camera_pose(T_hand_cam)
    hand.add_camera(name=wc['name'], pos=pos, quat=quat, fovy=fovy_deg(wc['K'], wc['height']))
    # the D435 (90 x 25 x 25 mm) just behind its colour lens, visual only
    body = T_hand_cam[:3, :3] @ np.array([0.0, 0.0, -0.0125]) + T_hand_cam[:3, 3]
    hand.add_geom(name='wrist_d435', type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.045, 0.0125, 0.0125], pos=body,
                  quat=quat_of(T_hand_cam[:3, :3]), rgba=[0.15, 0.15, 0.17, 1], contype=0, conaffinity=0, group=2)

    # table: a box for contact, its top a quad with the camera's texture
    t = scene['table']
    (x0, x1), (y0, y1), z = t['x_m'], t['y_m'], t['surface_z_m']
    thick = 0.05
    world.add_geom(name='table', type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, thick / 2],
                   pos=[(x0 + x1) / 2, (y0 + y1) / 2, z - thick / 2], rgba=[0.78, 0.78, 0.76, 1], friction=[0.8, 0.02, 0.001])
    spec.add_texture(name='table_top', type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(HERE / t['texture']))
    spec.add_material(name='table_top', textures=['', 'table_top'])
    # texture rows run from y_max (top) to y_min, columns along +x (scene.json)
    spec.add_mesh(name='table_top', uservert=[x0, y0, 0, x1, y0, 0, x1, y1, 0, x0, y1, 0],
                  usertexcoord=[0, 1, 1, 1, 1, 0, 0, 0], userface=[0, 1, 2, 0, 2, 3],
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)   # a flat quad (visual only)
    world.add_geom(name='table_top', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='table_top', material='table_top',
                   pos=[0, 0, z + 0.0005], contype=0, conaffinity=0, group=1)
    world.add_geom(name='floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], pos=[0, 0, z - 0.75],
                   rgba=[0.35, 0.36, 0.38, 1])

    # cups: free bodies, tapered as measured (wider at the bottom: they stand mouth-down)
    for name, c in scene['cups'].items():
        spec.add_mesh(name=f'cup_{name}', uservert=cone_vertices(c['bottom_diameter_m'] / 2, c['top_diameter_m'] / 2,
                                                                 c['height_m']).reshape(-1).tolist())
        cup = world.add_body(name=f'cup_{name}', pos=[*c['start_xy_m'], z])
        cup.add_freejoint(name=f'cup_{name}')
        cup.add_geom(name=f'cup_{name}', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'cup_{name}', rgba=c['rgba'],
                     mass=0.05, friction=[1.0, 0.02, 0.001], condim=4)

    # the static camera (calibrated, leveled) and lights
    sc = scene['static_camera']
    pos, quat = camera_pose(sc['T_base_cam'])
    world.add_camera(name=sc['name'], pos=pos, quat=quat, fovy=fovy_deg(sc['K'], sc['height']))
    world.add_light(name='key', pos=[0.5, 0.0, 2.0], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7], castshadow=True)
    world.add_light(name='fill', pos=[1.5, -1.0, 1.5], dir=[-0.6, 0.4, -0.6], diffuse=[0.3, 0.3, 0.3], castshadow=False)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960

    model = spec.compile()
    info = dict(tcp=model.site('tcp').id, arm_joints=[model.joint(f'joint{i}').id for i in range(1, 8)],
                arm_actuators=[model.actuator(f'actuator{i}').id for i in range(1, 8)], gripper=model.actuator('actuator8').id,
                fingers=[model.joint('finger_joint1').id, model.joint('finger_joint2').id], scene=scene)
    return model, info


if __name__ == '__main__':          # build check: python twin.py [--render out.png]
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--render', help='save the two camera views (needs an OpenGL context: MUJOCO_GL=egl on Linux)')
    args = p.parse_args()
    model, info = build()
    data = mujoco.MjData(model)
    data.qpos[info['arm_joints']] = info['scene']['teleop']['home_joints']
    mujoco.mj_forward(model, data)
    print('built:', model.nbody, 'bodies,', model.ngeom, 'geoms; TCP at home', data.site_xpos[info['tcp']].round(3))
    if args.render:
        r = mujoco.Renderer(model, 480, 640)
        views = []
        for cam in ('static_cam', 'wrist_cam'):
            r.update_scene(data, camera=cam)
            views.append(r.render())
        import imageio.v2 as imageio  # noqa: optional, only for this check
        imageio.imwrite(args.render, np.concatenate(views, 1))
        print('saved', args.render)
