# Video Learning – teaching robots by letting them watch

The internet is full of videos of people doing what robots should learn: picking things up, putting them away, stacking
them. But no video tells a robot which motor commands to use, and recording robot demonstrations by hand is slow and
expensive.

This project turns ordinary, unlabeled videos into robot skills. It watches a person handle objects on a table, works
out what the task was, and trains a policy that solves the same task in scenes it has never seen.

## The idea

A video shows **what** should change in the world: the cup ends up next to the book. That is the same for any body.
**How** to get there depends on the robot, and the robot can learn that in simulation. So the system goes through three
stages:

1. **Understand.** Extract the task from the video: which objects are moved, in which order, and where they end up
   (*next to X*, *on top of X*, *anywhere free*), together with the 3D path of the hand. Two independent models watch the
   clip, one looking at single frames, the other at motion, and a small learned network turns their impressions into the
   moments of grasping and releasing.
2. **Transfer.** Rebuild the scene in a physics simulator and adapt the human motion to a robot arm in many randomized
   scenes. Only attempts that actually succeed are kept, so a handful of videos becomes a large set of verified
   demonstrations.
3. **Act.** Train a policy on these demonstrations. It reacts to what is happening instead of replaying a recording.

One principle guides the design: **learn, don't hard-code**. Where a robot has to move differently from a human hand, it
should discover that from the consequences in simulation, not from hand-written rules.

## The goal

A robot that learns new tasks from YouTube videos, without labels and without task-specific programming, and whose
skills carry over to different real robots. The final step is a **world model**: a system that predicts the consequences
of its actions and can think a plan through before carrying it out.

## What works today

The full chain runs in simulation without any manual labeling, from video file to trained policy. It handles camera cuts
and changes of viewpoint, estimates the camera geometry itself, and derives multi-step tasks such as building a tower
without any task-specific code.

Success rates for pick-and-place in 100 unseen simulated scenes:

| | Normal | Object shifted just before the grasp |
|---|---|---|
| Replaying the recorded motion | 0 % | – |
| Policy trained on a scripted expert | 96 % | 57 % |
| **Policy trained on 11 videos** | **95 %** | **96 %** |

Learning from videos matches learning from a programmed expert and copes far better with disturbances, most likely because
people show more variety than a script does. (Mean of 3 training runs; cubes stand in for the objects, and the policy
receives object positions rather than images.)

## Getting started

You need Windows, [Python 3.13](https://www.python.org/downloads/), Git, about 11 GB of disk space and preferably an
NVIDIA GPU (developed on an RTX 5060 with 8 GB). One script creates the environment, downloads all models and runs the
tests:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1          # add -Cpu if you have no NVIDIA GPU
```

All models run locally; after setup, no video leaves your machine. Command-line output is in German.

**Try it without a video**, using a synthetic hand motion:

```powershell
.venv\Scripts\python scripts\video_to_trajectory.py --synthetic --play
```

**Use your own video.** Film a person moving one or more solid objects on a table, with the hands and objects clearly
visible. Then run, with the path to your clip:

```powershell
.venv\Scripts\python scripts\video_to_trajectory.py test_clip.mp4 --preview --compare
```

`--preview` draws the tracked hand and objects into the video, `--compare` shows the video next to the simulated robot.
This takes a few minutes per clip, and the results land in `data\from_video_test\`:

| File | Content |
|---|---|
| `test_clip_task.json` | the task as understood from the video |
| `test_clip_schritte.txt` | the same steps as sentences (in German) |
| `test_clip.npz` | the robot trajectory |
| `test_clip_preview.mp4` | the video with tracked hand and objects (`--preview`) |
| `test_clip_compare.mp4` | video and simulated robot side by side, with the understood steps in words next to them (`--compare`) |

A local vision-language model names the objects. You can also name them yourself: commas separate synonyms, slashes
separate different objects (`--object-prompt "mug,cup / book"`). Clips stored in `Trainings_Videos\` are kept as training
material; their results go to `data\from_video\` instead.

**Annotate videos in the graphical interface** and let the system learn from them:

```powershell
.venv\Scripts\python scripts\bewerten.py
```

The page opens in your browser at http://127.0.0.1:8765 and can only be reached from your own computer; `Ctrl+C` in the
terminal stops it. Drag new videos into the window, switch on *Mitschreiben* (record) and press `G` when the hand grasps
and `L` when it lets go, or have a suggestion computed and correct it. Finished videos are saved as an annotation table
next to the clips, and *Daraus lernen* (learn from this) trains the understanding network on them. The interface is in
German.

**Train a policy** on all clips processed this way, then watch it in new scenes:

```powershell
.venv\Scripts\python scripts\build_dataset.py --source video --episodes 1200
.venv\Scripts\python scripts\train_policy.py --data data\datasets\pick_place_video
.venv\Scripts\python scripts\eval_policy.py --policy data\policies\pick_place_video.pt --render human --n 3
```

For multi-step tasks, `scripts\run_multistep.py` trains and evaluates the skill policy. Every script explains its options
with `--help`.

## Under the hood

| Step | Approach | Built with |
|---|---|---|
| Hands | 21 landmarks per hand, lifted to 3D using the size of the hand | [MediaPipe](https://github.com/google-ai-edge/mediapipe) |
| Objects | The hand decides what matters: whatever it grasps is segmented and tracked, then recognized again after a cut | [SAM 2.1](https://github.com/facebookresearch/sam2), [DINOv2](https://github.com/facebookresearch/dinov2) |
| Names and relations | Text-prompted detection; a local vision-language model supplies the words | [YOLOE-26](https://github.com/ultralytics/ultralytics), [Qwen3.5](https://huggingface.co/Qwen) |
| Camera | Viewing angle and table plane from the image, separately for each shot | [MoGe-2](https://github.com/microsoft/moge), [PySceneDetect](https://www.scenedetect.com/) |
| Simulation | Franka Panda arm at a table, with the scene rebuilt from the video | [MuJoCo](https://mujoco.org), [Menagerie](https://github.com/google-deepmind/mujoco_menagerie) |
| Data generation | Motion mapped relative to the objects into new scenes, filtered by success (in the spirit of [MimicGen](https://mimicgen.github.io)) | own code |
| Policy | Flow matching that predicts short chunks of motion; it reproduces one of the demonstrated styles instead of averaging them | PyTorch |
| Multi-step tasks | One skill, trained on single steps, is executed step by step along the extracted task | own code |

The code follows the three stages: `vidlearn/video` and `vidlearn/task` (understand), `vidlearn/sim` (simulator),
`vidlearn/learn` (transfer and act). Command-line tools are in `scripts/`, tests in `tests/`.

## Where this is going

1. **Real YouTube footage.** Move from self-recorded clips to videos from the web. Progress is measured strictly: a clip
   counts only if the whole task was understood correctly *and* the policy solves it.
2. **Learning from consequences.** Fine-tune the policy with reinforcement learning, with rewards taken directly from the
   task seen in the video, and replace the remaining built-in motion aids with learned behavior.
3. **Seeing instead of being told.** Policies that work from camera images rather than known object positions.
4. **One video, many robots.** Train different robot arms from the same videos, first in simulation, then in the real
   world.
5. **Latent actions.** Learn a representation of actions directly from large amounts of unlabeled video.
6. **World model.** Predict what an action will cause, check plans before executing them, and practice in imagination. If
   several models disagree about the outcome, the robot knows it is on unfamiliar ground and should slow down.

## Licenses of the components

Most components are under permissive licenses (MIT, BSD, Apache 2.0). The exception is Ultralytics (YOLOE), which is
licensed under **AGPL-3.0**; keep this in mind if you redistribute the project or build on it.
