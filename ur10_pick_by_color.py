"""UR10 picks four coloured cubes one after another (green, blue, yellow, orange) and places each in its own slot, like the UR3 colour-pick demo.
Headless; records MP4 + GIF. python ur10_pick_by_color.py [--out DIR]"""
import argparse, os, subprocess, time
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); p.add_argument("--every", type=int, default=4); p.add_argument("--max-steps", type=int, default=9000)
p.add_argument("--focal", type=float, default=1.8, help="camera focal length; smaller is wider (the pick and place script uses 1.3)")
p.add_argument("--cam", default="1.8,-0.6,1.9,42.8,145.9", help="camera x,y,z,pitch_deg,yaw_deg (default frames all cubes and slots)")
args, _ = p.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "create_new_stage": False, "width": 960, "height": 540})
import numpy as np
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.robot.manipulators.examples.universal_robots import UR10
from isaacsim.robot.manipulators.examples.universal_robots.controllers.pick_place_controller import PickPlaceController
from isaacsim.sensors.camera import Camera

world = World(stage_units_in_meters=1.0); world.scene.add_default_ground_plane()
ur10 = world.scene.add(UR10(prim_path="/World/UR10", name="ur10", attach_gripper=True))
ur10.set_joints_default_state(positions=np.array([-np.pi / 2, -np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2, 0]))
S = 0.0515
colors = {"green": (0, 0.8, 0), "blue": (0, 0.2, 1), "yellow": (1, 0.85, 0), "orange": (1, 0.25, 0)}
pick = {"green": (0.45, 0.30), "blue": (0.62, 0.12), "yellow": (0.40, 0.55), "orange": (0.62, 0.40)}
place = {"green": (-0.35, 0.60), "blue": (-0.35, 0.72), "yellow": (-0.35, 0.84), "orange": (-0.35, 0.96)}
cubes = {}
for c, rgb in colors.items():
    cubes[c] = world.scene.add(DynamicCuboid(prim_path=f"/World/cube_{c}", name=f"cube_{c}", position=np.array([*pick[c], S / 2]), scale=np.array([S, S, S]), color=np.array(rgb)))
world.reset()
ur10.gripper.set_direction(value="x") if False else None
ctrl = PickPlaceController(name="pp", gripper=ur10.gripper, robot_articulation=ur10); art = ur10.get_articulation_controller()
cx, cy, cz, cpitch, cyaw = [float(v) for v in args.cam.split(",")]
cam = Camera(prim_path="/World/CineCam", resolution=(960, 540), position=np.array([cx, cy, cz]), orientation=euler_angles_to_quat(np.array([0.0, cpitch, cyaw]), degrees=True))
try: cam.set_focal_length(args.focal)
except Exception as e: print("focal", e)
cam.initialize(); [world.step(render=True) for _ in range(15)]
fdir = os.path.join(args.out, "color_frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
order = list(colors); k = 0; n = 0; wrote = 0; t0 = time.time(); ctrl.reset(); results = {}
while app.is_running() and k < len(order) and n < args.max_steps:
    ur10.gripper.update(); world.step(render=True)
    if not world.is_playing(): continue
    c = order[k]; cp, _ = cubes[c].get_world_pose(); jp = ur10.get_joint_positions()
    art.apply_action(ctrl.forward(picking_position=cp, placing_position=np.array([*place[c], S / 2]), current_joint_positions=jp, end_effector_offset=np.array([0, 0, 0.025])))
    if n % args.every == 0:
        rgb = cam.get_rgb()
        if rgb is not None and rgb.size:
            if rgb.dtype != np.uint8: rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
            Image.fromarray(rgb[..., :3]).save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
    if ctrl.is_done():
        cp, _ = cubes[c].get_world_pose(); err = float(np.linalg.norm(cp[:2] - np.array(place[c])))
        results[c] = round(err, 3); print(f"{c}: placed, error {err:.3f} m at step {n}", flush=True); k += 1; ctrl.reset()
    n += 1
print("RESULTS", results, "steps", n, "frames", wrote, round(time.time() - t0), "s", flush=True)
fps = max(1, 60 // args.every)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", os.path.join(args.out, "ur10_pick_by_color.mp4")], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "fps=10,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse", os.path.join(args.out, "ur10_pick_by_color.gif")], check=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
print("COLOR_DONE", flush=True); app.close()
