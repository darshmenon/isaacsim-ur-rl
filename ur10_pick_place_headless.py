"""UR10 pick and place in Isaac Sim (headless): suction gripper picks a cube and places it at a target; records an MP4 and GIF.
Run from the Isaac env: python ur10_pick_place.py [--out DIR] [--max-steps N]
"""
import argparse, os, subprocess, sys, time
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); p.add_argument("--max-steps", type=int, default=3500)
p.add_argument("--every", type=int, default=3); args, _ = p.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "create_new_stage": False, "width": 960, "height": 540})
import numpy as np
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.robot.manipulators.examples.universal_robots.controllers.pick_place_controller import PickPlaceController
from isaacsim.robot.manipulators.examples.universal_robots.tasks import PickPlace
from isaacsim.sensors.camera import Camera

world = World(stage_units_in_meters=1.0)
task = PickPlace(name="ur10_pick_place", cube_initial_position=np.array([0.45, 0.25, 0.0258]), target_position=np.array([0.2, 0.7, 0.0258]))
world.add_task(task); world.reset()
params = world.get_task("ur10_pick_place").get_params()
ur10 = world.scene.get_object(params["robot_name"]["value"]); cube_name = params["cube_name"]["value"]
ctrl = PickPlaceController(name="pick_place", gripper=ur10.gripper, robot_articulation=ur10)
art = ur10.get_articulation_controller()
cam = Camera(prim_path="/World/CineCam", resolution=(960, 540), position=np.array([1.6, -0.8, 1.25]),
             orientation=euler_angles_to_quat(np.array([0.0, 27.0, 137.0]), degrees=True))
try: cam.set_focal_length(1.3)
except Exception as e: print("focal", e)
cam.initialize()
for _ in range(15): world.step(render=True)
frames = Path = None
out = args.out; fdir = os.path.join(out, "pp_frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
ctrl.reset(); n = 0; wrote = 0; t0 = time.time(); done_step = None
while app.is_running() and n < args.max_steps:
    world.step(render=True)
    if not world.is_playing(): continue
    obs = world.get_observations()
    acts = ctrl.forward(picking_position=obs[cube_name]["position"], placing_position=obs[cube_name]["target_position"],
                        current_joint_positions=obs[params["robot_name"]["value"]]["joint_positions"], end_effector_offset=np.array([0, 0, 0.025]))
    art.apply_action(acts)
    if n % args.every == 0:
        rgb = cam.get_rgb()
        if rgb is not None and rgb.size:
            if rgb.dtype != np.uint8: rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(rgb[..., :3]).save(os.path.join(fdir, f"f_{wrote:05d}.png")); wrote += 1
    if ctrl.is_done() and done_step is None: done_step = n; print("controller done at step", n, flush=True)
    if done_step is not None and n > done_step + 60: break
    if n % 40 == 0:
        ee, _ = ur10.end_effector.get_world_pose(); cp = obs[cube_name]["position"]
        try: ev = ctrl.get_current_event()
        except Exception: ev = "?"
        try: closed = ur10.gripper.is_closed()
        except Exception: closed = "?"
        print("step", n, "event", ev, "ee", np.round(ee, 3), "cube", np.round(cp, 3), "dist", round(float(np.linalg.norm(ee - cp)), 3), "closed", closed, flush=True)
    n += 1
cube_pos = obs[cube_name]["position"]; print("cube final", np.round(cube_pos, 3), "target", np.round(obs[cube_name]["target_position"], 3), flush=True)
fps = max(1, int(60 / args.every))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", os.path.join(out, "ur10_pick_place.mp4")], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "f_%05d.png"), "-vf", "scale=640:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse", os.path.join(out, "ur10_pick_place.gif")], check=True)
open(os.path.join(out, "pp_done.txt"), "w").write(f"{wrote} frames, steps {n}, done_step {done_step}")
print("PICKPLACE_DONE", wrote, "frames", flush=True)
app.close()
